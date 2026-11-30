
from pathlib import Path

DATA_DIR = Path(__file__).parent

documents = list(DATA_DIR.glob("*.txt"))

print("=" * 55)
print("TECHNOVA SOLUTIONS - DATASET VALIDATION")
print("=" * 55)

total_words = 0

for document in documents:

    content = document.read_text(encoding="utf-8")

    word_count = len(content.split())
    character_count = len(content)

    total_words += word_count

    print(f"\nDocument: {document.name}")
    print(f"Words: {word_count}")
    print(f"Characters: {character_count}")
    print(f"Empty: {not content.strip()}")

print("\n" + "=" * 55)
print(f"Total documents: {len(documents)}")
print(f"Total words: {total_words}")
print("=" * 55)

if len(documents) == 6:
    print("SUCCESS: All six documents are available.")
else:
    print("WARNING: Expected six TXT documents.")

if any(not doc.read_text(encoding="utf-8").strip()
       for doc in documents):
    print("WARNING: Empty documents detected.")
