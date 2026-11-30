import argparse
import json
from exercisemaker.settings import INDEX_PATH


def main():
    parser = argparse.ArgumentParser(description="Wyszukiwanie tekstowe fragmentów zapisanego indeksu Docling")
    parser.add_argument("query", nargs="?", default="kwadratowa")
    args = parser.parse_args()
    with INDEX_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    for chunk in data.values():
        if args.query.casefold() in chunk["text"].casefold():
            print(chunk["metadata"])
            print(chunk["text"])
            print("-" * 80)


if __name__ == "__main__":
    main()
