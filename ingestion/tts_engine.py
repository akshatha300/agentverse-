import io
import re

try:
    from gtts import gTTS
except ImportError:
    gTTS = None


class TTSEngine:
    """Text-to-Speech synthesis engine using gTTS with browser HTML5 Web Speech API fallback."""

    @staticmethod
    def clean_text_for_speech(text: str) -> str:
        """Removes markdown tags, code blocks, emojis, and bullet formatting for clean natural speech."""
        if not text:
            return ""
        # Remove code blocks
        text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        # Remove markdown headers, bold, italics, backticks
        text = re.sub(r'[#\*`_>~]', '', text)
        # Remove markdown links [text](url) -> text
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
        # Remove non-alphanumeric emojis roughly
        text = re.sub(r'[^\w\s\.,\?!:\'\-]', '', text)
        # Normalize whitespace
        return ' '.join(text.split()).strip()

    @classmethod
    def text_to_speech(cls, text: str) -> bytes | None:
        return cls.text_to_audio_bytes(text)

    @classmethod
    def text_to_audio_bytes(cls, text: str) -> bytes | None:
        """Converts text into MP3 audio bytes using gTTS if available."""
        clean_txt = cls.clean_text_for_speech(text)
        if not clean_txt:
            return None

        # Keep audio speech reasonably concise (first 400 chars)
        if len(clean_txt) > 400:
            clean_txt = clean_txt[:400] + \
                "... Check the display for full details."

        if gTTS is not None:
            try:
                tts = gTTS(text=clean_txt, lang='en', slow=False)
                fp = io.BytesIO()
                tts.write_to_fp(fp)
                fp.seek(0)
                return fp.read()
            except Exception as e:
                print(f"[TTSEngine] gTTS synthesis info/fallback: {e}")
        return None

    @classmethod
    def get_browser_speech_html(cls, text: str) -> str:
        """Generates HTML5 Web Speech API snippet for native browser voice autoplay."""
        clean_txt = cls.clean_text_for_speech(
            text).replace('"', '\\"').replace('\n', ' ')
        if len(clean_txt) > 400:
            clean_txt = clean_txt[:400]
        return f"""
        <script>
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var msg = new SpeechSynthesisUtterance("{clean_txt}");
                msg.rate = 1.0;
                msg.pitch = 1.0;
                window.speechSynthesis.speak(msg);
            }}
        </script>
        """
