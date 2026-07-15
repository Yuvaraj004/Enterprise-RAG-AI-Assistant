from src.pipeline import RAGPipeline


def main():

    rag = RAGPipeline()

    rag.initialize()

    print("\nEnterprise RAG AI Assistant Ready\n")

    while True:

        question = input("You : ")

        if question.lower() in ["exit", "quit"]:

            break

        answer, sources = rag.ask(question)

        print("\nAI\n")

        print(answer)

        print("\nSources\n")

        for source in sources:

            print(f"Document   : {source['document']}")
            print(f"Department : {source['department']}")
            print(f"Page       : {source['page']}")
            print(f"Score      : {source['score']}")
            print("-" * 50)


if __name__ == "__main__":

    main()