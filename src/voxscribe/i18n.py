"""UI text in English and Spanish, plus OS-language detection."""

from __future__ import annotations

import os
import subprocess
import sys

UI_LANGS = ("en", "es")
DEFAULT_UI_LANG = "en"

TEXT: dict[str, dict[str, str]] = {
    "en": {
        "tagline": "Turn any video or audio into text, subtitles and translations, or clean up "
        "its sound. Everything stays on your computer.",
        "step1": "1. Choose your file",
        "drop": "Drop a video or audio file here, or click to choose",
        "formats": "Works with MP3, WAV, M4A, FLAC, MP4, MOV, MKV, WEBM and most other "
        "video and audio files.",
        "file_label": "Your video or audio file",
        "step2": "2. Options",
        "clean_label": "Clean background noise",
        "clean_info": "Makes voices clearer before the transcript is written. Recommended.",
        "translate_label": "Also translate into",
        "translate_info": "Optional. Tick as many languages as you like.",
        "adv": "Advanced settings",
        "model_label": "Accuracy",
        "model_info": "More accurate settings take longer and download a bigger file the first time.",
        "model_tiny": "Fastest (draft quality)",
        "model_base": "Fast (lower accuracy)",
        "model_small": "Balanced (recommended)",
        "model_medium": "Accurate (slower)",
        "model_large-v3-turbo": "Most accurate (slowest)",
        "strength_label": "Noise cleaning strength",
        "strength_info": "Higher removes more noise but can make voices sound slightly processed.",
        "source_label": "Language spoken in the file",
        "auto": "Detect automatically",
        "step3": "3. Get your transcript",
        "run": "Transcribe",
        "hint_nofile": "Choose a file in step 1 to enable this button.",
        "hint_ready": "Ready. Longer files take longer; you can leave this window open.",
        "stop": "Stop",
        "s_reading": "Reading your file",
        "s_cleaning": "Cleaning the audio",
        "s_download_model": "Downloading the speech model (one time only)",
        "s_load_model": "Getting the speech model ready",
        "s_detect_language": "Finding out which language is spoken",
        "s_transcribing": "Writing the transcript",
        "s_download_translator": "Downloading the translator (one time only)",
        "s_load_translator": "Getting the translator ready",
        "s_translating": "Translating",
        "s_saving": "Saving your files",
        "s_stopping": "Stopping…",
        "stopped": "Stopped. Nothing was saved.",
        "chip_read": "Read file",
        "chip_clean": "Clean audio",
        "chip_model": "Speech model",
        "chip_transcribe": "Transcribe",
        "chip_translate": "Translate",
        "chip_save": "Save",
        "steps_label": "Steps",
        "d_download": "{done} of {total}",
        "d_downloaded": "{done} downloaded",
        "d_download_start": "Starting the download…",
        "d_first_lines": "Writing the first lines…",
        "d_at": "At {pos} of {dur}",
        "d_translating": "{lang} ({index} of {count})",
        "h_load": "Bigger models take up to a minute to get ready.",
        "h_download": "This happens only once. Next time it starts straight away.",
        "h_detect": "Listening to the start of the file to find the language.",
        "tab_title_pct": "{pct}% · {title} — VoxScribe",
        "tab_title": "{title} — VoxScribe",
        "tab_title_done": "✓ Done — VoxScribe",
        "eta": "about {t} left",
        "eta_min": "{n} min",
        "eta_sec": "{n} sec",
        "done_title": "All done! Your transcript is ready.",
        "done_detail": "Spoken language: {lang} · Length: {dur}",
        "saved_in": "Saved in {path}",
        "skipped": "Not translated into {lang}: translation from {src} is not supported.",
        "transcript": "Transcript",
        "orig": "{lang} (original)",
        "copy": "Copy text",
        "copied": "Copied!",
        "listen": "Listen to cleaned audio",
        "downloads": "Download",
        "dl_srt": "YouTube subtitles (.srt) – {lang}",
        "dl_txt": "Plain text, no times (.txt) – {lang}",
        "dl_ts": "Text with times (.txt) – {lang}",
        "yt_help_title": "How to add these to YouTube",
        "yt_help": (
            "<ol>"
            "<li>Open <b>YouTube Studio</b> and click <b>Content</b>.</li>"
            "<li>Click the video, then click <b>Subtitles</b>.</li>"
            "<li>Click <b>Add language</b> and choose the language of the file.</li>"
            "<li>Under <b>Subtitles</b>, click <b>Add</b>, then <b>Upload file</b>.</li>"
            "<li>Choose <b>With timing</b>, click Continue and pick the <b>.srt</b> file "
            "for that language.</li>"
            "<li>Click <b>Publish</b>.</li></ol>"
            "<p>Each language is a separate file, so repeat steps 3 to 6 for every language. "
            'The plain text (.txt) file is only for the "Auto-sync" option.</p>'
        ),
        "dl_vtt": "Web subtitles (.vtt) – {lang}",
        "dl_json": "Data (.json) – {lang}",
        "dl_wav": "Cleaned audio (.wav)",
        "dl_zip": "Download everything (.zip)",
        "more_formats": "More formats",
        "open_folder": "Open output folder",
        "footer": "Everything runs on your computer. Your files are never uploaded.",
        "err_nofile": "Please choose a video or audio file first.",
        "err_unreadable": "This file couldn't be read. Try an MP3, WAV, MP4 or MOV file.",
        "err_nospeech": "We couldn't find any speech in this file. Check that people are "
        "talking clearly, or try turning on “Clean background noise”.",
        "err_generic": "Something went wrong ({err}). Please try again, or try a different file.",
        "err_offline": "The speech model isn't downloaded yet and the internet isn't "
        "reachable. Connect to the internet once, then try again.",
        "tab_transcribe": "Transcribe",
        "tab_clean": "Clean audio",
        "c_step3": "3. Clean your audio",
        "c_level_label": "How much noise to remove",
        "c_level_info": "Light keeps some natural room sound. Strong removes the most noise, "
        "but voices can sound less natural.",
        "c_level_light": "Light",
        "c_level_medium": "Medium (recommended)",
        "c_level_strong": "Strong",
        "c_even_label": "Even out the volume",
        "c_even_info": "Makes quiet and loud parts more even and sets the volume to YouTube's "
        "standard. Recommended.",
        "c_run": "Clean audio",
        "s_download_denoiser": "Downloading the noise-removal model (one time only)",
        "s_denoising": "Removing background noise",
        "s_polishing": "Evening out the volume",
        "chip_denoise": "Remove noise",
        "chip_volume": "Even out volume",
        "c_done_title": "All done! Your clean audio is ready.",
        "c_done_detail": "Length: {dur}",
        "c_done_volume": "The volume is set to YouTube's standard.",
        "c_before": "Before",
        "c_after": "After",
        "c_dl_wav": "Download WAV (best quality)",
        "c_dl_mp3": "Download MP3 (smaller file)",
        "err_offline_clean": "The noise-removal model isn't downloaded yet and the internet isn't "
        "reachable. Connect to the internet once, then try again.",
    },
    "es": {
        "tagline": "Convierte cualquier video o audio en texto, subtítulos y traducciones, o limpia "
        "su sonido. Todo se queda en tu computadora.",
        "step1": "1. Elige tu archivo",
        "drop": "Suelta aquí un archivo de video o audio, o haz clic para elegirlo",
        "formats": "Funciona con MP3, WAV, M4A, FLAC, MP4, MOV, MKV, WEBM y la mayoría de "
        "los demás archivos de video y audio.",
        "file_label": "Tu archivo de video o audio",
        "step2": "2. Opciones",
        "clean_label": "Limpiar el ruido de fondo",
        "clean_info": "Hace que las voces se oigan mejor antes de escribir la transcripción. "
        "Recomendado.",
        "translate_label": "Traducir también a",
        "translate_info": "Opcional. Marca todos los idiomas que quieras.",
        "adv": "Ajustes avanzados",
        "model_label": "Precisión",
        "model_info": "Los ajustes más precisos tardan más y descargan un archivo más grande "
        "la primera vez.",
        "model_tiny": "Muy rápido (calidad de borrador)",
        "model_base": "Rápido (menor precisión)",
        "model_small": "Equilibrado (recomendado)",
        "model_medium": "Preciso (más lento)",
        "model_large-v3-turbo": "El más preciso (el más lento)",
        "strength_label": "Intensidad de la limpieza de ruido",
        "strength_info": "Un valor más alto quita más ruido, pero las voces pueden sonar "
        "algo procesadas.",
        "source_label": "Idioma que se habla en el archivo",
        "auto": "Detectar automáticamente",
        "step3": "3. Obtén tu transcripción",
        "run": "Transcribir",
        "hint_nofile": "Elige un archivo en el paso 1 para activar este botón.",
        "hint_ready": "Listo. Los archivos largos tardan más; puedes dejar esta ventana abierta.",
        "stop": "Detener",
        "s_reading": "Leyendo tu archivo",
        "s_cleaning": "Limpiando el audio",
        "s_download_model": "Descargando el modelo de voz (solo la primera vez)",
        "s_load_model": "Preparando el modelo de voz",
        "s_detect_language": "Averiguando qué idioma se habla",
        "s_transcribing": "Escribiendo la transcripción",
        "s_download_translator": "Descargando el traductor (solo la primera vez)",
        "s_load_translator": "Preparando el traductor",
        "s_translating": "Traduciendo",
        "s_saving": "Guardando tus archivos",
        "s_stopping": "Deteniendo…",
        "stopped": "Detenido. No se guardó nada.",
        "chip_read": "Leer archivo",
        "chip_clean": "Limpiar audio",
        "chip_model": "Modelo de voz",
        "chip_transcribe": "Transcribir",
        "chip_translate": "Traducir",
        "chip_save": "Guardar",
        "steps_label": "Pasos",
        "d_download": "{done} de {total}",
        "d_downloaded": "{done} descargados",
        "d_download_start": "Empezando la descarga…",
        "d_first_lines": "Escribiendo las primeras líneas…",
        "d_at": "Va en {pos} de {dur}",
        "d_translating": "{lang} ({index} de {count})",
        "h_load": "Los modelos más grandes tardan hasta un minuto en estar listos.",
        "h_download": "Esto pasa solo una vez. La próxima vez empieza de inmediato.",
        "h_detect": "Escuchando el comienzo del archivo para encontrar el idioma.",
        "tab_title_pct": "{pct}% · {title} — VoxScribe",
        "tab_title": "{title} — VoxScribe",
        "tab_title_done": "✓ Listo — VoxScribe",
        "eta": "faltan unos {t}",
        "eta_min": "{n} min",
        "eta_sec": "{n} s",
        "done_title": "¡Listo! Tu transcripción está lista.",
        "done_detail": "Idioma hablado: {lang} · Duración: {dur}",
        "saved_in": "Guardado en {path}",
        "skipped": "No se tradujo a {lang}: no hay traducción desde {src}.",
        "transcript": "Transcripción",
        "orig": "{lang} (original)",
        "copy": "Copiar texto",
        "copied": "¡Copiado!",
        "listen": "Escuchar el audio limpio",
        "downloads": "Descargar",
        "dl_srt": "Subtítulos para YouTube (.srt) – {lang}",
        "dl_txt": "Texto sin tiempos (.txt) – {lang}",
        "dl_ts": "Texto con tiempos (.txt) – {lang}",
        "yt_help_title": "Cómo subirlos a YouTube",
        "yt_help": (
            "<ol>"
            "<li>Abre <b>YouTube Studio</b> y haz clic en <b>Contenido</b>.</li>"
            "<li>Haz clic en el video y luego en <b>Subtítulos</b>.</li>"
            "<li>Haz clic en <b>Agregar idioma</b> y elige el idioma del archivo.</li>"
            "<li>En <b>Subtítulos</b>, haz clic en <b>Agregar</b> y luego en "
            "<b>Subir archivo</b>.</li>"
            "<li>Elige <b>Con sincronización</b>, haz clic en Continuar y selecciona el "
            "archivo <b>.srt</b> de ese idioma.</li>"
            "<li>Haz clic en <b>Publicar</b>.</li></ol>"
            "<p>Cada idioma es un archivo distinto, así que repite los pasos 3 a 6 con cada "
            "idioma. El archivo de texto (.txt) sin tiempos es solo para la opción "
            '"Sincronización automática".</p>'
        ),
        "dl_vtt": "Subtítulos web (.vtt) – {lang}",
        "dl_json": "Datos (.json) – {lang}",
        "dl_wav": "Audio limpio (.wav)",
        "dl_zip": "Descargar todo (.zip)",
        "more_formats": "Más formatos",
        "open_folder": "Abrir la carpeta de resultados",
        "footer": "Todo se ejecuta en tu computadora. Tus archivos nunca se suben a internet.",
        "err_nofile": "Primero elige un archivo de video o audio.",
        "err_unreadable": "No se pudo leer este archivo. Prueba con un archivo MP3, WAV, MP4 o MOV.",
        "err_nospeech": "No encontramos voz en este archivo. Comprueba que se oiga a las "
        "personas hablando, o prueba a activar “Limpiar el ruido de fondo”.",
        "err_generic": "Algo salió mal ({err}). Inténtalo de nuevo o prueba con otro archivo.",
        "err_offline": "El modelo de voz aún no está descargado y no hay conexión a internet. "
        "Conéctate a internet una vez y vuelve a intentarlo.",
        "tab_transcribe": "Transcribir",
        "tab_clean": "Limpiar audio",
        "c_step3": "3. Limpia tu audio",
        "c_level_label": "Cuánto ruido quitar",
        "c_level_info": "Suave conserva algo del sonido natural de la habitación. Fuerte quita "
        "más ruido, pero las voces pueden sonar menos naturales.",
        "c_level_light": "Suave",
        "c_level_medium": "Medio (recomendado)",
        "c_level_strong": "Fuerte",
        "c_even_label": "Igualar el volumen",
        "c_even_info": "Hace más parejas las partes bajas y altas y ajusta el volumen al "
        "estándar de YouTube. Recomendado.",
        "c_run": "Limpiar audio",
        "s_download_denoiser": "Descargando el modelo de limpieza de ruido (solo la primera vez)",
        "s_denoising": "Quitando el ruido de fondo",
        "s_polishing": "Igualando el volumen",
        "chip_denoise": "Quitar ruido",
        "chip_volume": "Igualar volumen",
        "c_done_title": "¡Todo listo! Tu audio limpio está disponible.",
        "c_done_detail": "Duración: {dur}",
        "c_done_volume": "El volumen está ajustado al estándar de YouTube.",
        "c_before": "Antes",
        "c_after": "Después",
        "c_dl_wav": "Descargar WAV (mejor calidad)",
        "c_dl_mp3": "Descargar MP3 (archivo más pequeño)",
        "err_offline_clean": "El modelo de limpieza de ruido aún no está descargado y no hay "
        "conexión a internet. Conéctate a internet una vez y vuelve a intentarlo.",
    },
}

# Names of languages (Whisper code -> display name) per UI language.
LANG_NAMES: dict[str, dict[str, str]] = {
    "en": {
        "es": "Spanish (Español)",
        "en": "English",
        "zh": "Chinese – Simplified (简体中文)",
        "zh-Hant": "Chinese – Traditional (繁體中文)",
        "fr": "French (Français)",
        "pt": "Portuguese (Português)",
        "de": "German (Deutsch)",
        "it": "Italian (Italiano)",
        "ja": "Japanese (日本語)",
        "ko": "Korean (한국어)",
    },
    "es": {
        "es": "Español",
        "en": "Inglés (English)",
        "zh": "Chino simplificado (简体中文)",
        "zh-Hant": "Chino tradicional (繁體中文)",
        "fr": "Francés (Français)",
        "pt": "Portugués (Português)",
        "de": "Alemán (Deutsch)",
        "it": "Italiano",
        "ja": "Japonés (日本語)",
        "ko": "Coreano (한국어)",
    },
}

# Short names for messages / tab labels.
SHORT_NAMES: dict[str, dict[str, str]] = {
    "en": {
        "es": "Spanish",
        "en": "English",
        "zh": "Chinese (Simplified)",
        "zh-Hant": "Chinese (Traditional)",
        "fr": "French",
        "pt": "Portuguese",
        "de": "German",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
    },
    "es": {
        "es": "Español",
        "en": "Inglés",
        "zh": "Chino simplificado",
        "zh-Hant": "Chino tradicional",
        "fr": "Francés",
        "pt": "Portugués",
        "de": "Alemán",
        "it": "Italiano",
        "ja": "Japonés",
        "ko": "Coreano",
    },
}


def t(lang: str, key: str, /, **kwargs: object) -> str:
    text = TEXT.get(lang, TEXT[DEFAULT_UI_LANG]).get(key) or TEXT[DEFAULT_UI_LANG][key]
    return text.format(**kwargs) if kwargs else text


def short_name(lang: str, code: str | None) -> str:
    if not code:
        return "?"
    return SHORT_NAMES.get(lang, SHORT_NAMES["en"]).get(code, code)


def _from_locale_string(value: str | None) -> str | None:
    if not value:
        return None
    return "es" if value.strip().lower().replace("-", "_").startswith("es") else "en"


def detect_ui_language() -> str:
    """Guess the interface language (``en`` or ``es``) from the operating system."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["defaults", "read", "-g", "AppleLocale"],
                capture_output=True,
                text=True,
                timeout=3,
            ).stdout
            found = _from_locale_string(out)
            if found:
                return found
        elif sys.platform == "win32":
            import ctypes

            buf = ctypes.create_unicode_buffer(85)
            if ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, len(buf)):  # type: ignore[attr-defined]
                found = _from_locale_string(buf.value)
                if found:
                    return found
    except Exception:
        pass
    for var in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        found = _from_locale_string(os.environ.get(var))
        if found:
            return found
    return DEFAULT_UI_LANG
