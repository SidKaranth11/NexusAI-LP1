import os
import re


def load_documents(folder):
    documents = []

    for filename in os.listdir(folder):

        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join(folder, filename)

        with open(filepath, "r", encoding="utf-8-sig") as file:
            content = file.read().strip()

        # Extract document ID and title from the header.
        match = re.match(
            r"Document ID:\s*(.*?)\s+Title:\s*(.*?)\r?\n+(.*)",
            content,
            re.DOTALL
        )

        if match:
            document_id = match.group(1).strip()
            title = match.group(2).strip()
            text = match.group(3).strip()
        else:
            document_id = filename.replace(".txt", "")
            title = filename.replace(".txt", "")
            text = content

        documents.append({
            "text": text,
            "source": filename,
            "document_id": document_id,
            "title": title
        })

    return documents
