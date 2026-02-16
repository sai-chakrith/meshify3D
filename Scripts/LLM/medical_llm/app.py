from config import settings
from llm.gemini import GeminiProvider
from llm.ollama import OllamaProvider
from rag.retriever import Retriever


def main():
    """
    Main function for the medical LLM application.
    """
    # Initialize the LLM provider based on the environment setting
    if settings.LLM_PROVIDER == "gemini":
        try:
            llm_provider = GeminiProvider()
        except ValueError as e:
            print(f"Error initializing Gemini: {e}")
            return
    elif settings.LLM_PROVIDER == "ollama":
        llm_provider = OllamaProvider()
    else:
        print(
            f"Invalid LLM_PROVIDER: {settings.LLM_PROVIDER}. Please use 'gemini' or 'ollama'."
        )
        return

    # Initialize the retriever
    retriever = Retriever()

    print("Cervical Spine Medical LLM")
    print("==========================")
    print(f"Using LLM provider: {settings.LLM_PROVIDER}")
    print("Ask a question about cervical spine health (or type 'quit' to exit).")

    while True:
        user_question = input("\n> ")
        if user_question.lower() == "quit":
            break

        # Find the best match from the dataset
        match = retriever.find_best_match(user_question)

        if match:
            context = match["answer"]
            print(f'\nFound relevant context for: "{match["question"]}"')

            # Get the answer from the LLM
            answer = llm_provider.ask(user_question, context)

            print("\nAnswer:")
            print(answer)
        else:
            print(
                "\nSorry, I couldn't find a relevant context for your question in my knowledge base."
            )


if __name__ == "__main__":
    main()
