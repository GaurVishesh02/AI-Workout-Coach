import os
import logging
from services.config.workout_config import PROMPT

logger = logging.getLogger(__name__)

MODELS_TO_TRY = [
    os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b"
]


class LLMCoach:
    def __init__(self, groq_client):
        self.client = groq_client
        self.history = []
        self.system_prompt = PROMPT

    def _fallback_feedback(self, event, issue):
        if issue:
            return f"Keep your form tight! {issue}"
        if event == "workout_started":
            return "Let's crush this workout! Focus on your form and drive through each rep."
        if event == "set_completed":
            return "Awesome job completing that set! Rest up and get ready."
        if event == "workout_completed":
            return "Workout complete! Outstanding work today, keep it up."
        if event == "no_pose_detected":
            return "Please step back so your full body is visible in the camera."
        return "Keep going, stay strong!"

    def give_feedback(self, event, issue):
        prompt = f"Event: {event}"

        if issue:
            prompt += f" Form Issue: {issue}"

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history[-10:],
            {"role": "user", "content": prompt}
        ]

        for model_name in MODELS_TO_TRY:
            try:
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.4,
                )
                text = response.choices[0].message.content.strip()
                self.history.append({"role": "user", "content": prompt})
                self.history.append({"role": "assistant", "content": text})
                return text
            except Exception as e:
                logger.warning(f"Groq model {model_name} failed: {e}")
                continue

        fallback = self._fallback_feedback(event, issue)
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": fallback})
        return fallback
    