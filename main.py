import json
import logging
import os
import time
import urllib.error
import urllib.request
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from services.auth.login_wall import render_login_wall
from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech
from services.coaching.voice_pipeline import VoicePipeline, autoplay_audio
from services.config.workout_config import EXERCISE_OPTIONS, METRICS_FIELDS
from services.persistence.exercise_repository import get_users_exercises, init_db
from services.state.session_defaults import initial_session_defaults
from services.tracking.metrics import sync_metrics_update
from services.ui.style_loader import inject_local_font, inject_webrtc_styles, load_css
from services.vision.exercise_video_processor import VideoProcessorClass, create_pose_landmarker

load_dotenv()

_LOGGER = logging.getLogger(__name__)
_ICE_CACHE_TTL_SECONDS = 2700  # Refresh 1-hour TURN credentials before expiry.
_ICE_FAILURE_COOLDOWN_SECONDS = 60
_DEFAULT_STUN_SERVERS = [
    {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}
]


def _get_secret(key: str) -> str:
    """Read a secret from Streamlit secrets first, then environment variables."""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get(key, "").strip()


@st.cache_data(ttl=_ICE_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_hf_turn_servers(hf_token: str):
    """Fetch short-lived Hugging Face TURN credentials with explicit timeout."""
    req = urllib.request.Request(
        "https://fastrtc-turn-server-login.hf.space/credentials",
        headers={"X-HF-Access-Token": hf_token},
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        if response.status != 200:
            raise ValueError(f"HF TURN endpoint returned HTTP {response.status}")
        credentials = json.loads(response.read().decode("utf-8"))

    turn_urls = credentials.pop(
        "urls",
        ["turn:gradio-turn.com:80", "turn:gradio-turn.com:80?transport=tcp"],
    )
    return [{"urls": turn_urls, **credentials}]


@st.cache_data(ttl=_ICE_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_twilio_ice_servers(twilio_sid: str, twilio_token: str):
    """Fetch short-lived Twilio STUN/TURN ICE servers."""
    from twilio.rest import Client

    client = Client(twilio_sid, twilio_token)
    token = client.tokens.create(ttl=3600)
    return token.ice_servers


@st.cache_data(ttl=_ICE_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_cloudflare_ice_servers(key_id: str, api_token: str):
    """Fetch short-lived Cloudflare Realtime TURN ICE servers."""
    req = urllib.request.Request(
        f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
        data=json.dumps({"ttl": 3600}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        if response.status not in (200, 201):
            raise ValueError(f"Cloudflare TURN endpoint returned HTTP {response.status}")
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("iceServers", [])


@st.cache_data(ttl=_ICE_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_metered_ice_servers(domain: str, api_key: str):
    """Fetch Metered TURN/STUN ICE servers via domain + apiKey."""
    clean_domain = domain.replace("https://", "").replace("http://", "").strip("/")
    if "." not in clean_domain:
        clean_domain = f"{clean_domain}.metered.live"
    req = urllib.request.Request(
        f"https://{clean_domain}/api/v1/turn/credentials?apiKey={api_key}"
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        if response.status != 200:
            raise ValueError(f"Metered TURN endpoint returned HTTP {response.status}")
        servers = json.loads(response.read().decode("utf-8"))
    if not isinstance(servers, list) or not servers:
        raise ValueError("Metered TURN endpoint returned empty iceServers")
    return servers


@st.cache_data(ttl=_ICE_FAILURE_COOLDOWN_SECONDS, show_spinner=False)
def _probe_turn_provider(provider: str, key_a: str, key_b: str = ""):
    """Attempt TURN credential fetch; cache errors briefly so reruns don't stall."""
    try:
        if provider == "metered":
            servers = _fetch_metered_ice_servers(key_a, key_b)
            return servers, None
        if provider == "cloudflare":
            servers = _fetch_cloudflare_ice_servers(key_a, key_b)
            return servers, None
        if provider == "twilio":
            servers = _fetch_twilio_ice_servers(key_a, key_b)
            return servers, None
        if provider == "hf":
            servers = _fetch_hf_turn_servers(key_a)
            return servers, None
    except urllib.error.HTTPError as exc:
        _LOGGER.warning("TURN provider %s HTTP error %s", provider, exc.code)
        return None, f"{provider.upper()} TURN service returned HTTP {exc.code}."
    except Exception as exc:
        _LOGGER.warning("TURN provider %s failed: %s", provider, exc)
        return None, f"{provider.upper()} TURN lookup failed: {exc}"
    return None, None


def _prioritize_tcp_turn_for_server(ice_servers: list[dict]) -> list[dict]:
    """Order TURN entries so aiortc picks TLS/TCP (443/80) instead of UDP first.

    aiortc only uses the first turn/turns entry in iceServers; cloud NATs and
    firewalls frequently drop UDP TURN while allowing TCP/TLS on port 443.
    """
    expanded: list[tuple[int, dict]] = []
    for entry in ice_servers:
        urls = entry.get("urls", [])
        url_list = [urls] if isinstance(urls, str) else list(urls)
        for uri in url_list:
            lower = uri.lower()
            if lower.startswith("turns:") and "transport=tcp" in lower:
                priority = 0
            elif lower.startswith("turn:") and "transport=tcp" in lower:
                priority = 1
            elif lower.startswith(("turns:", "turn:")):
                priority = 2
            else:
                priority = 3
            new_entry = {**entry, "urls": uri}
            expanded.append((priority, new_entry))

    expanded.sort(key=lambda item: item[0])
    return [item[1] for item in expanded]


def _get_rtc_configurations():
    """Return (frontend_config, server_config, provider_name, warning_msg)."""
    turn_url = _get_secret("TURN_URL")
    if turn_url:
        urls = [u.strip() for u in turn_url.split(",") if u.strip()]
        turn_entry = {"urls": urls}
        turn_user = _get_secret("TURN_USERNAME")
        turn_cred = _get_secret("TURN_CREDENTIAL")
        if turn_user:
            turn_entry["username"] = turn_user
        if turn_cred:
            turn_entry["credential"] = turn_cred
        ice_servers = [*_DEFAULT_STUN_SERVERS, turn_entry]
        return (
            {"iceServers": ice_servers},
            {"iceServers": _prioritize_tcp_turn_for_server(ice_servers)},
            "Custom TURN",
            None,
        )

    metered_domain = _get_secret("METERED_DOMAIN")
    metered_api_key = _get_secret("METERED_API_KEY")
    if metered_domain and metered_api_key:
        servers, err = _probe_turn_provider("metered", metered_domain, metered_api_key)
        if servers:
            return (
                {"iceServers": servers},
                {"iceServers": _prioritize_tcp_turn_for_server(servers)},
                "Metered TURN",
                None,
            )
        stun_cfg = {"iceServers": list(_DEFAULT_STUN_SERVERS)}
        return stun_cfg, stun_cfg, "STUN only (Metered failed)", err

    cf_key_id = _get_secret("CLOUDFLARE_TURN_KEY_ID")
    cf_api_token = _get_secret("CLOUDFLARE_TURN_KEY_API_TOKEN")
    if cf_key_id and cf_api_token:
        servers, err = _probe_turn_provider("cloudflare", cf_key_id, cf_api_token)
        if servers:
            ice_servers = [*_DEFAULT_STUN_SERVERS, *servers]
            return (
                {"iceServers": ice_servers},
                {"iceServers": _prioritize_tcp_turn_for_server(ice_servers)},
                "Cloudflare TURN",
                None,
            )
        stun_cfg = {"iceServers": list(_DEFAULT_STUN_SERVERS)}
        return stun_cfg, stun_cfg, "STUN only (Cloudflare failed)", err

    twilio_sid = _get_secret("TWILIO_ACCOUNT_SID")
    twilio_token = _get_secret("TWILIO_AUTH_TOKEN")
    if twilio_sid and twilio_token:
        servers, err = _probe_turn_provider("twilio", twilio_sid, twilio_token)
        if servers:
            return (
                {"iceServers": servers},
                {"iceServers": _prioritize_tcp_turn_for_server(servers)},
                "Twilio TURN",
                None,
            )
        stun_cfg = {"iceServers": list(_DEFAULT_STUN_SERVERS)}
        return stun_cfg, stun_cfg, "STUN only (Twilio failed)", err

    hf_token = _get_secret("HF_TOKEN")
    if hf_token:
        servers, err = _probe_turn_provider("hf", hf_token)
        if servers:
            ice_servers = [*servers, *_DEFAULT_STUN_SERVERS]
            return (
                {"iceServers": ice_servers},
                {"iceServers": _prioritize_tcp_turn_for_server(ice_servers)},
                "Hugging Face TURN",
                None,
            )
        stun_cfg = {"iceServers": list(_DEFAULT_STUN_SERVERS)}
        return (
            stun_cfg,
            stun_cfg,
            "STUN only (HF unavailable)",
            f"Hugging Face TURN server is unavailable ({err}). Falling back to STUN only — cloud camera connections may fail until HF TURN recovers or Metered/Twilio/custom TURN is configured.",
        )

    stun_cfg = {"iceServers": list(_DEFAULT_STUN_SERVERS)}
    return (
        stun_cfg,
        stun_cfg,
        "STUN only (no TURN configured)",
        "No TURN server credentials detected in Secrets. Cloud WebRTC requires TURN (e.g. METERED_DOMAIN + METERED_API_KEY).",
    )


@st.cache_resource
def _ensure_db_initialized():
    init_db()
    return True


@st.cache_resource(show_spinner=False)
def _get_pose_landmarker():
    """Load and cache the MediaPipe lite pose model once per server process."""
    return create_pose_landmarker()


def _render_sidebar_stats(sidebar_stats_slot):
    """Render Progress and exercise-specific live metrics inside the sidebar placeholder."""
    with sidebar_stats_slot.container():
        st.divider()

        exercise = st.session_state.get("exercise_type")
        total_reps = st.session_state.get("reps")
        current_set_reps = st.session_state.get("current_set_reps")
        reps_per_set = st.session_state.get("reps_per_set")
        sets_completed = st.session_state.get("sets_completed")
        target_sets = st.session_state.get("target_sets")

        st.subheader("Progress")
        st.metric("Total Reps", f"{total_reps}")
        st.metric("Current Set Reps", f"{current_set_reps} / {reps_per_set}")
        st.metric("Sets Completed", f"{sets_completed} / {target_sets}")

        st.divider()

        if exercise == "Squats":
            st.subheader("Squat Metrics")
            st.metric("Knee Angle", f"{st.session_state.knee_angle}°")
            st.metric("Back Angle", f"{st.session_state.back_angle}°")
            st.metric("Depth Status", st.session_state.depth_status)
        elif exercise == "Push-ups":
            st.subheader("Push-up Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Body Alignment", st.session_state.body_alignment)
            st.metric("Hip Position", st.session_state.hip_status)
        elif exercise == "Biceps Curls (Dumbbell)":
            st.subheader("Curl Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Shoulder Stability", st.session_state.shoulder_status)
            st.metric("Swing Detection", st.session_state.swing_status)
        elif exercise == "Shoulder Press":
            st.subheader("Shoulder Press Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Arm Extension", st.session_state.extension_status)
            st.metric("Back Arch", st.session_state.back_arch_status)
        elif exercise == "Lunges":
            st.subheader("Lunge Metrics")
            st.metric("Front Knee Angle", f"{st.session_state.front_knee_angle}°")
            st.metric("Torso Angle", f"{st.session_state.torso_angle}°")
            st.metric("Balance Status", st.session_state.balance_status)


def _render_coach_outputs(audio_slot, feedback_slot):
    if st.session_state.get("audio_to_play"):
        autoplay_audio(st.session_state.audio_to_play, container=audio_slot)

    if st.session_state.get("coach_feedback"):
        feedback_slot.success(f"🤖 **Coach:** {st.session_state.coach_feedback}")


@st.fragment(run_every=0.5)
def _live_workout_fragment(sidebar_stats_slot, audio_slot, feedback_slot):
    """Refresh workout metrics and coach feedback without rerunning the entire app."""
    context = st.session_state.get("exercise-analysis")
    if not context or not hasattr(context, "state") or not context.state.playing:
        _render_sidebar_stats(sidebar_stats_slot)
        _render_coach_outputs(audio_slot, feedback_slot)
        return

    prev_saved_sets = st.session_state.get("last_saved_sets_completed", 0)
    sync_metrics_update(context)
    _render_sidebar_stats(sidebar_stats_slot)
    _render_coach_outputs(audio_slot, feedback_slot)

    if st.session_state.get("last_saved_sets_completed", 0) > prev_saved_sets:
        # Refresh Workout History table once when a set completes.
        st.rerun()

def main():
    st.set_page_config(
        page_icon="🏋️‍♀️",
        page_title="AI Real-time GYM Coach",
        initial_sidebar_state="expanded",
        layout="centered"
    )

    load_css(os.path.join(os.getcwd(), "static", "style.css"))
    inject_local_font(os.path.join(os.getcwd(), "static", "AdobeClean.otf"), "AdobeClean")
    st.markdown("<style>[data-testid='stAudio'] {display: none;}</style>", unsafe_allow_html=True)

    _ensure_db_initialized()

    if not render_login_wall():
        return 

    initial_session_defaults()

    if "voice_pipeline" not in st.session_state:
        try:
            api_key = os.environ.get("GROQ_API_KEY", "")

            if not api_key and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
                api_key = st.secrets["GROQ_API_KEY"]
            
            groq_client = Groq(api_key=api_key)
            llm_coach = LLMCoach(groq_client)
            tts = TextToSpeech()
            st.session_state.voice_pipeline = VoicePipeline(llm_coach, tts)
        except Exception as e:
            st.session_state.voice_pipeline = None

    workout_started = st.session_state.get("workout_started", False)
    
    with st.sidebar:
        st.title("🏋️HEALTH AI GUIDE")

        if st.session_state.username:
            st.caption(f"👤 Login as {st.session_state.username}")

        st.divider()

        st.subheader("Workout Plan")

        if not workout_started:
            plan_exercise = st.selectbox("Exercise", options=EXERCISE_OPTIONS, key="plan_exercise")

            plan_sets = st.number_input("Sets", min_value=1, max_value=50, key="plan_sets", step=1)

            plan_reps = st.number_input("Reps per Set", min_value=1, max_value=50, key="plan_reps", step=1)

            st.markdown("")

            start_session_button = st.button("Start Workout", width="stretch", key="start_session_button")

            if start_session_button:
                st.session_state.exercise_type = plan_exercise
                st.session_state.target_sets = int(plan_sets)
                st.session_state.reps_per_set = int(plan_reps)
                st.session_state.reps = 0
                st.session_state.sets_completed = 0
                st.session_state.current_set_reps = 0
                st.session_state.workout_completed = False
                st.session_state.workout_started = True
                st.session_state.set_cycle_started_at = time.time()
                st.session_state.last_saved_sets_completed = 0
                st.session_state.audio_to_play = None
                st.session_state.coach_feedback = ""

                for field_key, default_val in METRICS_FIELDS.get(plan_exercise, {}).items():
                    st.session_state[field_key] = default_val

                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_started",
                        exercise=plan_exercise,
                        metrics={}
                    )
                    
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.session_state.last_notified_sets_completed = 0
                st.session_state.last_notified_workout_complete = False
                st.rerun()
        else:
            exercise = st.session_state.get("exercise_type")
            sets = st.session_state.get("target_sets")
            reps = st.session_state.get("reps_per_set")

            st.info(f"**{exercise}** -- {sets} Sets / {reps} Reps")

            end_session_button = st.button("End Workout", key="end_session_button", width="stretch")

            if end_session_button:
                st.session_state.workout_started = False
                
                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_completed",
                        exercise=exercise,
                        metrics={}
                    )
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.rerun()

        sidebar_stats_slot = st.empty() if workout_started else None

    st.title("AI Real-time GYM Coach")
    st.markdown(
        """
        <p style='font-size: 20px; color: #fff; margin-top: 10px; margin-bottom: 25px;'>
            Real-time pose detection with proactive AI voice coaching
        </p>
        """, 
        unsafe_allow_html=True
    )
 
    audio_slot = st.empty()
    feedback_slot = st.empty()

    if not workout_started:
        _render_coach_outputs(audio_slot, feedback_slot)

        st.markdown(
            """
            <div style="
                border: 10px dashed #444;
                border-radius: 0px;
                padding: 48px 32px;
                text-align: center;
                color: #888;
                margin-top: 32px;
                margin-bottom: 32px;
            ">
                <h2 style="color:#ccc; margin-bottom:8px;">👈 Set your workout plan</h2>
                <p style="font-size:1.05rem;">
                    Choose your exercise, sets and reps in the sidebar,<br>
                    then click <strong>Start Workout</strong> to activate the camera and AI coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        frontend_rtc_cfg, server_rtc_cfg, rtc_provider, rtc_warning = _get_rtc_configurations()
        if rtc_warning:
            st.warning(rtc_warning)

        pose_landmarker = _get_pose_landmarker()

        context = webrtc_streamer(
            key="exercise-analysis",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: VideoProcessorClass(landmarker=pose_landmarker),
            rtc_configuration=frontend_rtc_cfg,
            server_rtc_configuration=server_rtc_cfg,
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            async_processing=True
        )

        if context.state.playing:
            _live_workout_fragment(sidebar_stats_slot, audio_slot, feedback_slot)
        else:
            _render_sidebar_stats(sidebar_stats_slot)
            _render_coach_outputs(audio_slot, feedback_slot)
            inject_webrtc_styles()

            with st.expander("Camera / WebRTC Diagnostics", expanded=False):
                frontend_urls = [s.get("urls") for s in frontend_rtc_cfg.get("iceServers", [])]
                server_urls = [s.get("urls") for s in server_rtc_cfg.get("iceServers", [])]
                st.write(f"**ICE Provider:** {rtc_provider}")
                st.write(f"**Frontend ICE URLs:** `{frontend_urls}`")
                st.write(f"**Server ICE Priority:** `{server_urls[:3]}`")
                st.caption("If using Brave, turn off Brave Shields for this site if camera negotiation stalls.")
                if st.button("Refresh TURN Credentials", key="refresh_turn_btn"):
                    _fetch_metered_ice_servers.clear()
                    _fetch_cloudflare_ice_servers.clear()
                    _fetch_twilio_ice_servers.clear()
                    _fetch_hf_turn_servers.clear()
                    _probe_turn_provider.clear()
                    st.rerun()

    st.divider()

    st.markdown("#### Workout History")

    user_id = st.session_state.get("user_id", 0)

    if isinstance(user_id, int):
        history_rows = get_users_exercises(user_id)

        arr = [
            {
                "Exercise": row['exercise_name'],
                "Reps": row['reps'],
                "Sets": row['sets'],
                "Time (sec)": row['time'],
                "Date": row['created_at']
            }
            for row in history_rows
        ]

        df = pd.DataFrame(arr)

        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"]).dt.date
            agg_df = df.groupby(["Exercise", "Date"]).agg({
                "Reps": 'sum',
                "Sets": "sum",
                "Time (sec)": "sum"
            }).reset_index()
            agg_df.index += 1
            st.table(agg_df, border="horizontal")
        else:
            st.info("No workout history found.")


if __name__ == "__main__":
    main()
    