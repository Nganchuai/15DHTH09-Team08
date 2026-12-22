import os
import json
import joblib

SOURCE = "legged_gym/resources/motions/h1/stable_punch.pkl"
OUTPUT_DIR = "HR17_DATA_SPLIT"

train_names = [
    "0-ACCAD_Male2MartialArtsPunches_c3d_E3 -  cross left_poses",
    "0-KIT_3_punch_right01_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E11 - body hook right t2_poses",
    "0-KIT_291_punching03_poses",
    "0-KIT_572_punch_right04_poses",
    "0-KIT_3_punch_left04_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E16 - body jab left_poses",
    "0-KIT_572_punch_left05_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E10 - body hook right_poses",
    "0-KIT_572_punch_right05_poses",
    "0-KIT_572_punch_left02_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E6 -  hook right_poses",
    "0-KIT_572_punch_right02_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E1 -  Jab left_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E5 -  hook left_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E12 - backfist right_poses",
    "0-KIT_572_punch_right03_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E4 -  cross right_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E7 - uppercut left_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E14 - body cross left t2_poses",
]

validation_names = [
    "0-ACCAD_Male2MartialArtsPunches_c3d_E2 -  Jab right_poses",
    "0-KIT_572_punch_left01_poses",
    "0-KIT_572_punch_left04_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E11 - backfist left_poses",
]

test_names = [
    "0-ACCAD_Male2MartialArtsPunches_c3d_E9 - body hook left_poses",
    "0-KIT_442_Punch01_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E8 - uppercut right_poses",
    "0-ACCAD_Male2MartialArtsPunches_c3d_E14 - body cross right_poses",
    "0-KIT_572_punch_right01_poses",
]

print("Dang doc du lieu goc...")
data = joblib.load(SOURCE)

all_names = train_names + validation_names + test_names

assert len(all_names) == len(set(all_names)), "Phat hien sequence bi trung!"
assert set(all_names) == set(data.keys()), "Danh sach sequence bi thieu hoac sai ten!"

os.makedirs(OUTPUT_DIR, exist_ok=True)

splits = {
    "train": train_names,
    "validation": validation_names,
    "test": test_names,
}

manifest = {
    "seed": 42,
    "source": SOURCE,
    "splits": {}
}

for split_name, names in splits.items():
    split_data = {name: data[name] for name in names}
    output_path = os.path.join(OUTPUT_DIR, split_name + ".pkl")

    joblib.dump(split_data, output_path)

    frame_count = sum(
        len(motion["root_trans_offset"])
        for motion in split_data.values()
    )

    manifest["splits"][split_name] = {
        "sequence_count": len(split_data),
        "frame_count": frame_count,
        "sequence_names": names,
        "file": output_path,
    }

    print(
        "{}: {} sequences | {} frames | {}".format(
            split_name, len(split_data), frame_count, output_path
        )
    )

manifest_path = os.path.join(OUTPUT_DIR, "split_manifest.json")

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=4)

print("\nDa tao xong cac tap du lieu.")
print("Manifest:", manifest_path)
print("Tong sequence:", len(all_names))
print(
    "Tong frame:",
    sum(len(m["root_trans_offset"]) for m in data.values())
)
