from src.pipeline import RAGPipeline

def test():
    rag = RAGPipeline()
    rag.initialize()
    question = "What is the candidate's CGPA in M.Sc. Data Science?"
    answer, sources = rag.ask(question)
    print("\nAI Answer:")
    print(answer)
    print("\nSources:")
    for source in sources:
        print(f"- {source['document']} (Page {source['page']})")

if __name__ == "__main__":
    test()
