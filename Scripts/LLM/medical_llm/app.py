from config import settings
from llm.gemini import GeminiProvider
from llm.gemini_vision import GeminiVisionProvider
from llm.ollama import OllamaProvider
from rag.retriever import Retriever
from rag.pipeline_context import PipelineContextLoader
from rag.mesh_renderer import MeshSnapshotRenderer


def main():
    """
    Main function for the medical LLM application.
    Supports text-only and multimodal (vision) modes.
    """
    # Initialize the LLM provider based on the environment setting
    vision_mode = False

    if settings.LLM_PROVIDER == "gemini":
        try:
            llm_provider = GeminiProvider()
            # Also prepare vision provider
            try:
                vision_provider = GeminiVisionProvider()
                vision_mode = True
            except Exception:
                vision_provider = None
        except ValueError as e:
            print(f"Error initializing Gemini: {e}")
            return
    elif settings.LLM_PROVIDER == "ollama":
        llm_provider = OllamaProvider()
        vision_provider = None
    else:
        print(
            f"Invalid LLM_PROVIDER: {settings.LLM_PROVIDER}. Please use 'gemini' or 'ollama'."
        )
        return

    # Initialize the retriever (Q&A knowledge base)
    retriever = Retriever()

    # Initialize mesh renderer for vision mode
    renderer = MeshSnapshotRenderer() if vision_mode else None

    print("Cervical Spine Medical LLM + Vision")
    print("====================================")
    print(f"Using LLM provider: {settings.LLM_PROVIDER}")
    print(f"Vision mode: {'enabled' if vision_mode else 'disabled'}")
    print()
    print("Commands:")
    print("  Type a question to ask about cervical spine health")
    print("  /load <path>     - Load pipeline output directory for context")
    print("  /mesh <path>     - Analyze a mesh file visually (requires vision)")
    print("  /scan <path>     - Analyze CT volume slices (requires vision)")
    print("  /context         - Show loaded pipeline context")
    print("  quit             - Exit")
    print()

    pipeline_context = ""
    pipeline_dir = None

    while True:
        user_input = input("\n> ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break

        # --- Command: Load pipeline context ---
        if user_input.startswith("/load "):
            path = user_input[6:].strip()
            try:
                loader = PipelineContextLoader(path)
                pipeline_context = loader.build_context(include_model_info=True)
                pipeline_dir = path
                print(f"\nLoaded pipeline context from: {path}")
                print(f"Context length: {len(pipeline_context)} chars")
            except Exception as e:
                print(f"\nError loading pipeline context: {e}")
            continue

        # --- Command: Show loaded context ---
        if user_input.strip() == "/context":
            if pipeline_context:
                print(f"\n{pipeline_context}")
            else:
                print("\nNo pipeline context loaded. Use /load <path>")
            continue

        # --- Command: Analyze mesh visually ---
        if user_input.startswith("/mesh "):
            if not vision_mode:
                print("\nVision mode not available. Set LLM_PROVIDER=gemini with a valid API key.")
                continue

            parts = user_input[6:].strip().split(" ", 1)
            mesh_path = parts[0]
            question = parts[1] if len(parts) > 1 else "Describe this 3D mesh of a cervical vertebra. What do you observe about its shape, surface quality, and any potential abnormalities?"

            print(f"\nRendering mesh views for: {mesh_path}")
            try:
                images_b64 = renderer.render_mesh_to_base64(mesh_path)
                print(f"  Rendered {len(images_b64)} views")

                combined_context = pipeline_context or ""
                answer = vision_provider.ask_with_base64_images(
                    question, images_b64, combined_context
                )
                print(f"\nAnswer:\n{answer}")
            except Exception as e:
                print(f"\nError analyzing mesh: {e}")
            continue

        # --- Command: Analyze CT scan ---
        if user_input.startswith("/scan "):
            if not vision_mode:
                print("\nVision mode not available.")
                continue

            parts = user_input[6:].strip().split(" ", 1)
            volume_path = parts[0]
            question = parts[1] if len(parts) > 1 else "Analyze these CT scan slices of the cervical spine. Describe what you see and any notable findings."

            print(f"\nRendering CT slices for: {volume_path}")
            try:
                images_b64 = renderer.render_ct_slices_to_base64(volume_path, num_slices=3)
                print(f"  Rendered {len(images_b64)} slices")

                combined_context = pipeline_context or ""
                answer = vision_provider.ask_with_base64_images(
                    question, images_b64, combined_context
                )
                print(f"\nAnswer:\n{answer}")
            except Exception as e:
                print(f"\nError analyzing scan: {e}")
            continue

        # --- Regular question: use RAG + pipeline context ---
        user_question = user_input

        # Combine Q&A retrieval with pipeline context
        match = retriever.find_best_match(user_question)
        combined_context = ""

        if match:
            combined_context += f"Knowledge Base Match:\nQ: {match['question']}\nA: {match['answer']}\n\n"

        if pipeline_context:
            combined_context += f"Patient Pipeline Data:\n{pipeline_context}\n"

        if combined_context:
            answer = llm_provider.ask(user_question, combined_context)
            print(f"\nAnswer:\n{answer}")
        else:
            print(
                "\nNo relevant context found. Try loading pipeline data with /load <path> first."
            )


if __name__ == "__main__":
    main()
