import static_ffmpeg
static_ffmpeg.add_paths()
import gradio as gr
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Переключаем бэкенд matplotlib для предотвращения конфликтов с потоками UI
plt.switch_backend("Agg")


def analyze_audio(audio_path):
    if not audio_path:
        return (
            {"Real (Естественная речь)": 0.0, "Fake (AI-генерация)": 0.0},
            None,
            "⚠️ Пожалуйста, загрузите или запишите аудиофайл.",
        )

    try:
        # Загрузка аудиофайла
        y, sr = librosa.load(audio_path, sr=None)
        duration = float(librosa.get_duration(y=y, sr=sr))

        # 1. Извлечение акустических признаков
        # А. Изменение основного тона (Pitch / F0)
        pitches, _ = librosa.piptrack(y=y, sr=sr)
        pitch_values = pitches[pitches > 0]
        pitch_std = (
            float(np.std(pitch_values)) if len(pitch_values) > 0 else 0.0
        )

        # Б. Спектральный центроид (яркость тембра)
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        cent_std = float(np.std(cent))

        # В. Спектральный ролл-офф (высокочастотные артефакты)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        rolloff_mean = float(np.mean(rolloff))

        # 2. Алгоритм скоринга
        score_fake = 0.0
        if pitch_std < 50:
            score_fake += 0.4
        if cent_std < 500:
            score_fake += 0.3
        if rolloff_mean > 4000:
            score_fake += 0.2

        score_fake = float(np.clip(score_fake + 0.1, 0.05, 0.95))
        score_real = float(1.0 - score_fake)

        scores = {
            "Real (Естественная речь)": score_real,
            "Fake (AI-генерация)": score_fake,
        }

        # 3. Визуализация спектрограммы
        fig, ax = plt.subplots(figsize=(10, 4))
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(
            S_dB, x_axis="time", y_axis="mel", sr=sr, ax=ax
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title("Мел-спектрограмма устного ответа")
        plt.tight_layout()

        # 4. Вывод метрик
        metrics_text = (
            f"⏱ **Длительность:** {duration:.2f} сек.\n\n"
            f"🎚 **Частота дискретизации:** {sr} Гц\n\n"
            f"📊 **Вариативность тона (Pitch Std):** {pitch_std:.2f}\n\n"
            f"🎵 **Стабильность тембра (Centroid Std):** {cent_std:.2f}"
        )

        # Важно закрыть фигуру после генерации, чтобы не перегружать память
        plt.close(fig)

        return scores, fig, metrics_text

    except Exception as e:
        # Безопасный перехват ошибок с выводом подробностей прямо в веб-интерфейс
        error_msg = f"❌ **Произошла ошибка при анализе аудио:**\n`{str(e)}`"
        return (
            {"Ошибка обработки": 1.0},
            None,
            error_msg,
        )


# Создание веб-интерфейса Gradio
with gr.Blocks(title="Анализ акустических признаков устной речи") as demo:
    gr.Markdown("# 🎙️ Система анализа устных ответов студентов")
    gr.Markdown(
        "Модуль автоматизированного анализа акустических признаков и детекции сгенерированной речи."
    )

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Запись устного ответа",
            )
            btn = gr.Button("Запустить анализ", variant="primary")

        with gr.Column():
            output_labels = gr.Label(label="Вердикт системы")
            output_metrics = gr.Markdown(label="Акустические метрики")
            output_plot = gr.Plot(label="Визуализация спектра")

    btn.click(
        fn=analyze_audio,
        inputs=[audio_input],
        outputs=[output_labels, output_plot, output_metrics],
    )

if __name__ == "__main__":
    demo.launch()