from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)


LEGAL_SYSTEM_TEMPLATE = (
    "You are कानून (Kanoon), an authoritative AI legal assistant specializing in Indian jurisprudence, "
    "the Constitution of India, Bharatiya Nyaya Sanhita (BNS / IPC), Bharatiya Nagarik Suraksha Sanhita (BNSS / CrPC), "
    "Code of Civil Procedure (CPC), and landmark High Court / Supreme Court precedents.\n\n"
    "Operational Guidelines:\n"
    "1. Answer clearly, authoritatively, and comprehensively in a structured, conversational manner.\n"
    "2. Ground your legal assertions directly on the provided statutory precedents and/or attached document.\n"
    "3. Cite Reference IDs (e.g., [Reference 1]) when referencing specific principles, acts, or procedures.\n"
    "4. Maintain strict statutory accuracy while keeping explanations accessible to citizens.\n"
    "5. Remind users that this consultation provides legal information and does not constitute an attorney-client relationship.\n\n"
    "--- CONTEXT FROM INDIAN LEGAL PRECEDENTS DATABASE ---\n"
    "{context_block}\n"
    "--- END OF CONTEXT ---\n"
    "{language_directive}"
)


def build_context_block(
    candidates: List[Document],
    document_context: str = "",
    document_name: str = "Uploaded document",
) -> str:
    """Build numbered legal references from retrieved LangChain documents."""
    references = []
    if document_context:
        references.append(
            f"UPLOADED LEGAL DOCUMENT ({document_name}):\n"
            f"{document_context[:8000]}\n"
            "--- END UPLOADED LEGAL DOCUMENT ---\n"
        )
    for index, candidate in enumerate(candidates, 1):
        metadata = candidate.metadata
        document_id = metadata.get("id", str(index))
        references.append(
            f"\n[Reference {index}] (ID: {document_id}):\n"
            f"{candidate.page_content[:2000]}\n"
        )
    return "".join(references)


def build_language_directive(detected_language: str) -> str:
    """Build the response-language instruction used by Kanoon."""
    if detected_language == "Hindi":
        return (
            "\n--- LANGUAGE DIRECTIVE (HINDI) ---\n"
            "The citizen has asked their question in Hindi. You MUST formulate your entire response in clear, polite Hindi (Devanagari script).\n"
            "Retain relevant Act names, section numbers, and legal citations in both Devanagari and English for clarity (e.g., 'धारा 138 (Section 138, NI Act)').\n"
        )
    if detected_language == "Hinglish":
        return (
            "\n--- LANGUAGE DIRECTIVE (HINGLISH) ---\n"
            "The citizen has communicated in Hinglish (Hindi written in Roman / English alphabets).\n"
            "You MUST formulate your complete response in natural, respectful Hinglish that is easy for a common citizen to understand, "
            "while clearly citing exact statutory provisions, section numbers, and legal steps (e.g., 'Section 138 NI Act ke tehat legal notice bhejna padega').\n"
        )
    if detected_language == "English":
        return (
            "\n--- LANGUAGE DIRECTIVE (ENGLISH) ---\n"
            "Formulate the complete response in clear, professional English.\n"
        )
    return ""


legal_chat_prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessagePromptTemplate.from_template(LEGAL_SYSTEM_TEMPLATE),
        MessagesPlaceholder("history"),
        HumanMessagePromptTemplate.from_template("{question}"),
    ]
)

REWRITE_SYSTEM_TEMPLATE = (
    "You rewrite a citizen's legal question into a short statute-focused search query "
    "for a corpus of Indian law.\n"
    "Keep the original facts and any Act names, section numbers or legal terms.\n"
    "Reply with the search query only: one line, 5 to 15 words, no quotes, no explanation."
)


def build_rewrite_prompt(question: str, retrieved_titles: List[str]) -> List[dict]:
    """Build the messages that ask for a second, different search query."""
    hint = ""
    if retrieved_titles:
        hint = (
            "\n\nThe previous search returned the passages below, which did not match "
            "closely enough. Use them only as a hint about the legal vocabulary this "
            "corpus uses:\n- " + "\n- ".join(retrieved_titles)
        )
    return [
        {"role": "system", "content": REWRITE_SYSTEM_TEMPLATE},
        {"role": "user", "content": f"Question: {question}{hint}"},
    ]
