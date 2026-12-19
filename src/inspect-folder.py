
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

IGNORED = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".idea",
    ".vscode",
}

IMPORTANT_EXTENSIONS = {
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt",
    ".onnx", ".json", ".yaml", ".yml", ".toml",
    ".csv", ".wav", ".mp3", ".flac", ".m4a",
    ".model", ".txt", ".py", ".zip",
}

counts = Counter()
total_files = 0
total_size = 0

def format_size(size):
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.2f} KB"
    if size < 1024**3:
        return f"{size / 1024**2:.2f} MB"
    return f"{size / 1024**3:.2f} GB"

def inspect(folder, prefix=""):
    global total_files, total_size

    entries = sorted(
        [p for p in folder.iterdir()
         if p.name not in IGNORED],
        key=lambda p: (p.is_file(), p.name.lower())
    )

    for index, path in enumerate(entries):
        last = index == len(entries) - 1
        connector = "└── " if last else "├── "
        next_prefix = prefix + ("    " if last else "│   ")

        if path.is_dir():
            print(f"{prefix}{connector}📁 {path.name}/")
            inspect(path, next_prefix)

        else:
            size = path.stat().st_size
            total_files += 1
            total_size += size
            counts[path.suffix.lower() or "[no extension]"] += 1

            print(
                f"{prefix}{connector}📄 {path.name}"
                f" ({format_size(size)})"
            )

print("=" * 75)
print("MEETINGAI FULL PROJECT INSPECTION")
print("=" * 75)
print(f"\nProject root: {ROOT}\n")

inspect(ROOT)

print("\n" + "=" * 75)
print("FILE SUMMARY")
print("=" * 75)

print(f"Total files: {total_files}")
print(f"Total size: {format_size(total_size)}")

print("\nFiles by extension:")
for extension, count in counts.most_common():
    print(f"{extension}: {count}")

print("\n" + "=" * 75)
print("IMPORTANT MODEL AND DATA FILES")
print("=" * 75)

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    if any(part in IGNORED for part in path.parts):
        continue

    if path.suffix.lower() in IMPORTANT_EXTENSIONS:
        print(f"{path.relative_to(ROOT)}")

print("\nInspection completed.")
