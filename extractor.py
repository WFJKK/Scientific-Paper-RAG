from typing import List, Dict, Optional
from dataclasses import dataclass
import re


@dataclass
class Equation:
    """Container for a mathematical equation extracted from LaTeX."""
    latex: str
    label: Optional[str]
    equation_number: int
    section: str
    context_before: str
    context_after: str
    equation_type: str


@dataclass
class TextChunk:
    """A chunked segment of cleaned LaTeX text."""
    content: str
    section: str
    chunk_number: int
    char_start: int
    char_end: int


class LaTeXRAGExtractor:
    """High-level extractor for preparing LaTeX documents for RAG."""

    def __init__(self, chunk_size: int = 1000, context_window: int = 200):
        self.chunk_size = chunk_size
        self.context_window = context_window

    def process_file(self, filepath: str) -> Dict:
        """Process a LaTeX file end-to-end."""
        with open(filepath, "r", encoding="utf-8") as f:
            raw_content = f.read()

        cleaned_text = self._clean_tex_for_text(raw_content)
        text_chunks = self._chunk_text(cleaned_text)
        equations = self._extract_equations(raw_content)
        title_authors = self._extract_title_and_authors(raw_content)
        abstract = self._extract_abstract(raw_content)

        return {
            "text_chunks": text_chunks,
            "equations": equations,
            "title": title_authors.get("title"),
            "authors": title_authors.get("authors"),
            "abstract": abstract,
            "metadata": {
                "num_text_chunks": len(text_chunks),
                "num_equations": len(equations),
            },
        }

    def _extract_abstract(self, content: str) -> Optional[str]:
        """
        Extract abstract from LaTeX document supporting \abstract{...} and
        \begin{abstract}...\end{abstract} formats.
        """
        abstract = None
        abstract_start = content.find("\\abstract{")

        if abstract_start != -1:
            brace_count = 0
            start_content = abstract_start + len("\\abstract{")
            i = start_content
            while i < len(content):
                if content[i] == "{" and (i == 0 or content[i - 1] != "\\"):
                    brace_count += 1
                elif content[i] == "}" and (i == 0 or content[i - 1] != "\\"):
                    if brace_count == 0:
                        abstract = content[start_content:i].strip()
                        break
                    brace_count -= 1
                i += 1

        if not abstract:
            abstract_match = re.search(
                r"\\begin\{abstract\}(.*?)\\end\{abstract\}", content, re.DOTALL
            )
            if abstract_match:
                abstract = abstract_match.group(1).strip()

        if not abstract:
            return None

        abstract = re.sub(r"(?<!\\)%.*$", "", abstract, flags=re.MULTILINE)
        abstract = re.sub(r"\\textbf\{([^}]*)\}", r"\1", abstract)
        abstract = re.sub(r"\\textit\{([^}]*)\}", r"\1", abstract)
        abstract = re.sub(r"\\emph\{([^}]*)\}", r"\1", abstract)
        abstract = re.sub(r"\\cite\{([^}]*)\}", r"[citation]", abstract)
        abstract = re.sub(r"\\ref\{([^}]*)\}", r"[ref]", abstract)
        abstract = re.sub(r"\\eqref\{([^}]*)\}", r"[eq]", abstract)
        abstract = re.sub(r"\\[a-zA-Z]+\*?\s*", "", abstract)
        abstract = re.sub(r"\s+", " ", abstract)
        return abstract.strip() if abstract.strip() else None

    def _extract_title_and_authors(self, content: str) -> Dict:
        """Extract title and author information from the LaTeX preamble."""
        title_match = re.search(r"\\title\{([^}]*)\}", content, re.DOTALL)
        if title_match:
            title = title_match.group(1).strip()
            title = re.sub(r"\\boldmath\s*", "", title)
            title = re.sub(r"\\[a-zA-Z]+\s*", "", title).strip()
        else:
            title = None

        author_pattern = r"\\author(?:\[[^\]]*\])?\{([^}]+)\}"
        author_matches = re.findall(author_pattern, content)
        if author_matches:
            authors = []
            for author_text in author_matches:
                cleaned = re.sub(r"\\thanks\{.*?\}", "", author_text, flags=re.DOTALL)
                cleaned = re.sub(r"\\email\{.*?\}", "", cleaned)
                cleaned = re.sub(r"\\[a-zA-Z]+\s*", "", cleaned)
                cleaned = cleaned.rstrip(",").strip()
                if cleaned:
                    authors.append(cleaned)
            if authors:
                return {"title": title, "authors": authors}

        authors_match = re.search(r"\\author\{([^}]*)\}", content, re.DOTALL)
        if authors_match:
            authors_raw = authors_match.group(1).strip()
            cleaned = re.sub(r"\\thanks\{.*?\}", "", authors_raw, flags=re.DOTALL)
            cleaned = cleaned.replace("\\\\", "\n").replace("\\and", "\n")
            cleaned = re.sub(r"\\email\{.*?\}", "", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            authors = [a.strip() for a in cleaned.split("\n") if a.strip()]
            return {"title": title, "authors": authors}

        return {"title": title, "authors": None}

    def _clean_tex_for_text(self, content: str) -> str:
        """Clean LaTeX for text extraction while preserving semantic structure."""
        content = re.sub(r"(?<!\\)%.*$", "", content, flags=re.MULTILINE)
        body = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", content, re.DOTALL)
        if body:
            content = body.group(1)

        content = re.sub(r"\\section\*?\{([^}]+)\}", r"\n\n# \1\n\n", content)
        content = re.sub(r"\\subsection\*?\{([^}]+)\}", r"\n\n## \1\n\n", content)
        content = re.sub(r"\\subsubsection\*?\{([^}]+)\}", r"\n\n### \1\n\n", content)
        content = re.sub(r"\\begin\{equation\*?\}", r"\n$$", content)
        content = re.sub(r"\\end\{equation\*?\}", r"$$\n", content)
        content = re.sub(r"\\begin\{align\*?\}", r"\n$$\\begin{align}", content)
        content = re.sub(r"\\end\{align\*?\}", r"\\end{align}$$\n", content)
        content = re.sub(r"\\label\{([^}]+)\}", r"[label:\1]", content)
        content = re.sub(r"\\ref\{([^}]+)\}", r"[ref:\1]", content)
        content = re.sub(r"\\eqref\{([^}]+)\}", r"[eq:\1]", content)
        content = re.sub(r"\\cite\{([^}]+)\}", r"[cite:\1]", content)
        content = re.sub(r"\\textbf\{([^}]+)\}", r"\1", content)
        content = re.sub(r"\\textit\{([^}]+)\}", r"\1", content)
        content = re.sub(r"\\emph\{([^}]+)\}", r"\1", content)
        content = re.sub(
            r"\\begin\{figure\}.*?\\caption\{([^}]+)\}.*?\\end\{figure\}",
            r"\n[Figure: \1]\n",
            content,
            flags=re.DOTALL,
        )
        content = re.sub(
            r"\\begin\{table\}.*?\\caption\{([^}]+)\}.*?\\end\{table\}",
            r"\n[Table: \1]\n",
            content,
            flags=re.DOTALL,
        )
        content = re.sub(r"\\includegraphics.*?\{[^}]+\}", "", content)
        content = re.sub(r"\\newpage", "\n\n", content)
        content = re.sub(r"\\\\", "\n", content)
        content = re.sub(r"\s+", " ", content)
        return content.strip()

    def _chunk_text(self, content: str) -> List[TextChunk]:
        chunks = []
        current_section = "Introduction"
        chunk_counter = 0
        parts = re.split(r"(^# .+$)", content, flags=re.MULTILINE)
        position = 0
        for part in parts:
            if part.startswith("# "):
                current_section = part[2:].strip()
                position += len(part)
                continue
            section_chunks = self._split_into_chunks(part, current_section, chunk_counter, position)
            chunks.extend(section_chunks)
            chunk_counter += len(section_chunks)
            position += len(part)
        return chunks

    def _split_into_chunks(
        self, text: str, section: str, start_counter: int, start_pos: int
    ) -> List[TextChunk]:
        chunks = []
        paragraphs = text.split("\n\n")
        current_chunk = ""
        chunk_start = start_pos
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                chunks.append(
                    TextChunk(
                        content=current_chunk.strip(),
                        section=section,
                        chunk_number=start_counter + len(chunks),
                        char_start=chunk_start,
                        char_end=chunk_start + len(current_chunk),
                    )
                )
                chunk_start += len(current_chunk)
                current_chunk = ""
            current_chunk += para + "\n\n"
        if current_chunk.strip():
            chunks.append(
                TextChunk(
                    content=current_chunk.strip(),
                    section=section,
                    chunk_number=start_counter + len(chunks),
                    char_start=chunk_start,
                    char_end=chunk_start + len(current_chunk),
                )
            )
        return chunks

    def _extract_equations(self, content: str) -> List[Equation]:
        equations = []
        current_section = "Introduction"
        equation_counter = 0
        patterns = [
            (r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", "display"),
            (r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}", "display"),
            (r"\\\[(.*?)\\\]", "display"),
            (r"\$\$(.*?)\$\$", "display"),
        ]
        for pattern, eq_type in patterns:
            for match in re.finditer(pattern, content, re.DOTALL):
                equation_counter += 1
                latex = match.group(1).strip()
                start_pos = match.start()
                end_pos = match.end()
                label_match = re.search(r"\\label\{([^}]+)\}", latex)
                label = label_match.group(1) if label_match else None
                clean_latex = re.sub(r"\\label\{[^}]+\}", "", latex).strip()
                context_start = max(0, start_pos - self.context_window)
                context_end = min(len(content), end_pos + self.context_window)
                context_before = self._clean_context(content[context_start:start_pos])
                context_after = self._clean_context(content[end_pos:context_end])
                section_matches = re.findall(r"\\section\*?\{([^}]+)\}", content[:start_pos])
                if section_matches:
                    current_section = section_matches[-1]
                equations.append(
                    Equation(
                        latex=clean_latex,
                        label=label,
                        equation_number=equation_counter,
                        section=current_section,
                        context_before=context_before[-self.context_window :],
                        context_after=context_after[: self.context_window],
                        equation_type=eq_type,
                    )
                )
        return equations

    def _clean_context(self, text: str) -> str:
        text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL)
        text = re.sub(r"\\\[.*?\\\]", "", text, flags=re.DOTALL)
        text = re.sub(r"\$[^\$]+\$", "", text)
        text = re.sub(r"\\[a-zA-Z]+\*?\{[^}]*\}", "", text)
        text = re.sub(r"\\[a-zA-Z]+", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def format_for_vector_db(self, extraction_result: Dict) -> List[Dict]:
        """Format extracted content for vector database ingestion."""
        entries = []
        if extraction_result.get("title"):
            title_text = f"Document Title: {extraction_result['title']}\nThis is the title of the paper."
            entries.append({"text": title_text, "metadata": {"type": "title", "title": extraction_result["title"]}})
        if extraction_result.get("authors"):
            authors_list = extraction_result["authors"]
            authors_text = (
                f"Paper Authors: {', '.join(authors_list)}\n"
                f"This paper was written by {len(authors_list)} author(s): {', '.join(authors_list)}."
            )
            entries.append({"text": authors_text, "metadata": {"type": "authors", "authors": authors_list}})
        if extraction_result.get("abstract"):
            abstract_text = (
                f"Abstract: {extraction_result['abstract']}\n\n"
                f"This abstract summarizes the main ideas, contributions, and findings of the paper "
                f"titled '{extraction_result.get('title', 'this paper')}'."
            )
            entries.append({"text": abstract_text, "metadata": {"type": "abstract", "abstract": extraction_result["abstract"]}})
        if extraction_result.get("title") and extraction_result.get("authors"):
            metadata_parts = [
                f"Paper: {extraction_result['title']}",
                f"Authors: {', '.join(extraction_result['authors'])}",
            ]
            if extraction_result.get("abstract"):
                metadata_parts.append(f"Abstract: {extraction_result['abstract']}")
            combined_text = "\n\n".join(metadata_parts)
            entries.append({
                "text": combined_text,
                "metadata": {
                    "type": "paper_metadata",
                    "title": extraction_result["title"],
                    "authors": extraction_result["authors"],
                    "has_abstract": extraction_result.get("abstract") is not None,
                },
            })
        for chunk in extraction_result["text_chunks"]:
            is_important = any(
                keyword in chunk.section.lower()
                for keyword in ["introduction", "conclusion", "discussion", "summary", "abstract", "result"]
            )
            entries.append({
                "text": chunk.content,
                "metadata": {
                    "type": "text",
                    "section": chunk.section,
                    "chunk_number": chunk.chunk_number,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "is_important_section": is_important,
                },
            })
        for eq in extraction_result["equations"]:
            text_summary = [f"Section: {eq.section}", f"Equation: {eq.latex}"]
            if eq.label:
                text_summary.append(f"Label: {eq.label}")
            if eq.context_before:
                text_summary.append(f"Context Before: {eq.context_before}")
            if eq.context_after:
                text_summary.append(f"Context After: {eq.context_after}")
            entries.append({
                "text": " | ".join(text_summary),
                "metadata": {
                    "type": "equation",
                    "latex": eq.latex,
                    "label": eq.label,
                    "equation_number": eq.equation_number,
                    "section": eq.section,
                    "equation_type": eq.equation_type,
                },
            })
        return entries



    


