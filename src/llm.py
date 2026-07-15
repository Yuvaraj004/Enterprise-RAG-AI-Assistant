import os

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


class GeminiLLM:

    def __init__(self):

        self.llm = ChatGoogleGenerativeAI(

            model="gemini-3.1-flash-lite",

            google_api_key=os.getenv("GOOGLE_API_KEY"),

            temperature=0.3
        )

    def generate_answer(self, context, question):

        prompt = f"""

You are an Enterprise AI Assistant.

Answer ONLY using the provided context.

If the answer is not available in the context, simply say

"I couldn't find that information in the uploaded documents."

Context:

{context}

Question:

{question}

"""

        response = self.llm.invoke(prompt)

        content = response.content
        if isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            return "".join(text_parts)
        return str(content)