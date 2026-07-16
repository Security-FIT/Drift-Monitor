"""
Drift monitoring configuration: metadata file paths and known attack IDs per dataset.

Fill in METADATA_PATHS with the metadata locations of your environment before
running drift analysis.
"""

# Paths to protocol/metadata files for each dataset
METADATA_PATHS: dict[str, str] = {
    "ASVspoof2019LA_train": "/storage/brno2/home/vojteskas/deepfakes/datasets/LA19/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trl.txt",
    "ASVspoof2019LA_eval":  "/storage/brno2/home/vojteskas/deepfakes/datasets/LA19/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
    "ASVspoof2021DF":       "/storage/brno2/home/vojteskas/deepfakes/datasets/DF21/trial_metadata.txt",
    "ASVspoof5":            "/storage/brno2/home/vojteskas/deepfakes/datasets/ASVspoof5/ASVspoof5.eval.track_1.tsv",
}

# Column name for attack type in each dataset's metadata file.
# Used by DriftMonitor to look up attack type from file name.
ATTACK_TYPE_COLUMN: dict[str, str] = {
    "ASVspoof2019LA_train": "SYSTEM_ID",
    "ASVspoof2019LA_eval":  "SYSTEM_ID",
    "ASVspoof2021LA":       "MODIF",
    "ASVspoof2021DF":       "MODIF",
    # ATTACK_LABEL = specific system ID (A26, A27...); ATTACK_TAG = category (AC1, AC2...)
    "ASVspoof5":            "ATTACK_LABEL",
}

# Column separator for each metadata file
METADATA_SEP: dict[str, str] = {
    "ASVspoof2019LA_train": " ",
    "ASVspoof2019LA_eval":  " ",
    "ASVspoof2021LA":       " ",
    "ASVspoof2021DF":       " ",
    "ASVspoof5":            " ",
}

# Column headers for each metadata file (must match the file's actual format)
METADATA_COLUMNS: dict[str, list[str]] = {
    "ASVspoof2019LA_train": ["SPEAKER_ID", "AUDIO_FILE_NAME", "-", "SYSTEM_ID", "KEY"],
    "ASVspoof2019LA_eval":  ["SPEAKER_ID", "AUDIO_FILE_NAME", "-", "SYSTEM_ID", "KEY"],
    "ASVspoof2021LA":       ["SPEAKER_ID", "AUDIO_FILE_NAME", "_1", "_2", "MODIF", "KEY", "_3", "VARIANT"],
    "ASVspoof2021DF":       ["SPEAKER_ID", "AUDIO_FILE_NAME", "_1", "SOURCE", "MODIF", "KEY", "_2", "VARIANT", "_3", "_4", "_5", "_6", "_7"],
    "ASVspoof5":            ["SPEAKER_ID", "AUDIO_FILE_NAME", "GENDER", "CODEC", "CODEC_Q", "CODEC_SEED", "ATTACK_TAG", "ATTACK_LABEL", "KEY", "-"],
}

# Attack IDs seen during ASVspoof2019 training — all others are treated as "unknown".
KNOWN_ATTACK_IDS: list[str] = ["A01", "A02", "A03", "A04", "A05", "A06"]
