
import torch
import torch.nn.functional as F
import numpy as np

from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering


class DiarizationEngine:
        
    def __init__(
        self,
        window_seconds=2.5,
        hop_seconds=1.25,
        min_window_seconds=1.0
    ):
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.sample_rate = 16000
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        self.min_window_seconds = min_window_seconds

        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": self.device}
        )

        self.model.eval()
  
    

    def _extract_embedding(self, segment):

        signal = torch.tensor(
            segment,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            embedding = self.model.encode_batch(signal)

        embedding = embedding.reshape(1, -1)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding.squeeze(0).cpu().numpy()

    def _create_windows(self, audio, chunks):

        windows = []

        window_size = int(
            self.window_seconds * self.sample_rate
        )

        hop_size = int(
            self.hop_seconds * self.sample_rate
        )

        min_size = int(
            self.min_window_seconds * self.sample_rate
        )

        for chunk in chunks:

            chunk_start = max(
                0,
                int(chunk["start"] * self.sample_rate)
            )

            chunk_end = min(
                len(audio),
                int(chunk["end"] * self.sample_rate)
            )

            segment = audio[chunk_start:chunk_end]

            if len(segment) < min_size:
                continue

            if len(segment) <= window_size:
                starts = [0]
            else:
                starts = list(
                    range(
                        0,
                        len(segment) - window_size + 1,
                        hop_size
                    )
                )

                final_start = len(segment) - window_size

                if starts[-1] != final_start:
                    starts.append(final_start)

            for local_start in starts:

                local_end = min(
                    local_start + window_size,
                    len(segment)
                )

                window = segment[local_start:local_end]

                if len(window) < min_size:
                    continue

                start_time = (
                    chunk_start + local_start
                ) / self.sample_rate

                end_time = (
                    chunk_start + local_end
                ) / self.sample_rate

                windows.append({
                    "start": start_time,
                    "end": end_time,
                    "embedding_audio": window
                })

        return windows

    def _cluster_embeddings(self, embeddings, speaker_count):

        number_of_windows = len(embeddings)

        if number_of_windows == 1:
            return np.array([0])

        count = min(
            int(speaker_count),
            number_of_windows
        )

        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.cluster import KMeans

        # 1. Cosine similarity diagnostics
        similarities = cosine_similarity(embeddings)

        upper = similarities[
            np.triu_indices_from(similarities, k=1)
        ]

        print("\nCOSINE SIMILARITY:")
        print("Minimum:", upper.min())
        print("Maximum:", upper.max())
        print("Mean:", upper.mean())
        print("Standard deviation:", upper.std())

        # 2. Embedding diagnostics
        print("\nEMBEDDINGS SHAPE:", embeddings.shape)
        print(
            "EMBEDDING VARIANCE:",
            np.var(embeddings, axis=0).mean()
        )
        print("NUMBER OF WINDOWS:", len(embeddings))

        # 3. Test K-Means without changing actual algorithm
        print("\nK-MEANS DIAGNOSTICS:")

        for k in [2, 3, 4]:

            test_model = KMeans(
                n_clusters=min(k, number_of_windows),
                random_state=42,
                n_init=20
            )

            test_labels = test_model.fit_predict(embeddings)

            unique, cluster_counts = np.unique(
                test_labels,
                return_counts=True
            )

            print(
                f"KMEANS k={k}:",
                dict(zip(unique, cluster_counts))
            )

        
        clustering = KMeans(
        n_clusters=count,
        random_state=42,
        n_init=20
       )

        labels = clustering.fit_predict(embeddings)

        unique, cluster_counts = np.unique(
        labels,
         return_counts=True
        )

        print("\nK-MEANS FINAL CLUSTER DISTRIBUTION:")
        print(dict(zip(unique, cluster_counts)))

        return labels


    def _build_turns(self, windows, labels):

        if not windows:
            return []

        turns = []

        for index, (window, label) in enumerate(
            zip(windows, labels)
        ):

            center = (
                window["start"] + window["end"]
            ) / 2

            if index == 0:
                start = window["start"]
            else:
                previous_center = (
                    windows[index - 1]["start"]
                    + windows[index - 1]["end"]
                ) / 2

                start = max(
                    window["start"],
                    (previous_center + center) / 2
                )

            if index == len(windows) - 1:
                end = window["end"]
            else:
                next_center = (
                    windows[index + 1]["start"]
                    + windows[index + 1]["end"]
                ) / 2

                end = min(
                    window["end"],
                    (center + next_center) / 2
                )

            if end <= start:
                continue

            speaker = f"Speaker {int(label) + 1}"

            if (
                turns
                and turns[-1]["speaker"] == speaker
                and start <= turns[-1]["end"] + 0.05
            ):

                turns[-1]["end"] = max(
                    turns[-1]["end"],
                    end
                )

            else:

                turns.append({
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "speaker": speaker
                })

        return turns

    def identify_speakers(
        self,
        audio,
        chunks,
        speaker_count
    ):

        if audio is None or len(audio) == 0:
            return []

        if not chunks:
            return []

        windows = self._create_windows(
            audio,
            chunks
        )

        if not windows:
            return []

        embeddings = []

        for window in windows:

            embedding = self._extract_embedding(
                window["embedding_audio"]
            )

            embeddings.append(embedding)

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        labels = self._cluster_embeddings(
            embeddings,
            speaker_count
        )

        results = self._build_turns(
            windows,
            labels
        )

        return results
