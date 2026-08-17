import base64
import io
import fitz  # PyMuPDF
from PIL import Image
import ollama
from langchain_core.documents import Document


def image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def describe_diagram(image_bytes: bytes, model_name: str = "moondream") -> str:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size

        # Only describe actual substantial diagrams/plots (prevents processing small icons/borders)
        if width < 250 or height < 250:
            return ""

        b64_data = image_to_base64(image_bytes)
        prompt = (
            "Analyze this technical chart, plot, or diagram. "
            "Summarize the labels, trends, and key insights in 2 concise sentences."
        )

        response = ollama.generate(
            model=model_name,
            prompt=prompt,
            images=[b64_data],
            stream=False
        )
        return response.get("response", "").strip()
    except Exception:
        return ""


def load_pdf_with_visuals(file_path: str, vision_model: str = "moondream") -> list[Document]:
    doc = fitz.open(file_path)
    documents = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text("text").strip()

        visual_descriptions = []
        image_list = page.get_images(full=True)

        # Limit to max 2 diagrams per page to prevent OOM
        for img_info in image_list[:2]:
            try:
                xref = img_info[0]
                base_img = doc.extract_image(xref)
                description = describe_diagram(
                    base_img["image"], model_name=vision_model)
                if description:
                    visual_descriptions.append(
                        f"\n[FIGURE/CHART ON PAGE {page_num + 1}]: {description}"
                    )
            except Exception:
                continue

        combined_content = page_text
        if visual_descriptions:
            combined_content += "\n\n" + "\n\n".join(visual_descriptions)

        if combined_content.strip():
            documents.append(
                Document(
                    page_content=combined_content,
                    metadata={"source": file_path, "page": page_num + 1}
                )
            )

    doc.close()
    return documents
