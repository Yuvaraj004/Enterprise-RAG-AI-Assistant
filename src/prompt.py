class PromptBuilder:

    def build(self, context, question, chat_history=None):
        """
        Builds the prompt for the Gemini LLM.
        Enforces use of context, citation format, and includes conversation history if available.
        """
        history_str = ""
        if chat_history:
            history_str = "\n-----------------------\nChat History\n-----------------------\n"
            for msg in chat_history[-6:]:  # Include last 6 messages (3 turns) to keep context concise
                role = "User" if msg["role"] == "user" else "Assistant"
                history_str += f"{role}: {msg['content']}\n"

        prompt = f"""You are an Enterprise AI Assistant.

Use ONLY the provided context to answer the question. Do not assume or extrapolate.

If the answer cannot be found in the context, reply with:
"I couldn't find that information in the uploaded documents."

When answering, you MUST cite your sources. For every fact or statement you retrieve from a source, add an inline citation in the format [Filename, Page X] at the end of the sentence or clause (e.g. "...as shown in the guidelines [Recruitment_Guidelines.pdf, Page 3]").
Only cite sources that are present in the Context.

-----------------------
Context
-----------------------

{context}
{history_str}
-----------------------
Question
-----------------------

{question}

-----------------------
Answer
-----------------------
"""
        return prompt