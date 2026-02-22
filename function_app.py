import azure.functions as func
import json
import os
import sys
import base64
from datetime import datetime, timezone
from pathlib import Path

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

# Add LLM module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Scripts", "LLM", "medical_llm"))


@app.route(route="", methods=["GET"])
def serve_homepage(req: func.HttpRequest) -> func.HttpResponse:
    """
    Serve the main HTML page.
    """
    try:
        # Get the directory where the function app is located
        current_dir = os.path.dirname(os.path.realpath(__file__))
        html_path = os.path.join(current_dir, "static", "index.html")
        
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        
        return func.HttpResponse(
            html_content,
            mimetype="text/html",
            status_code=200
        )
    except FileNotFoundError:
        return func.HttpResponse(
            "Homepage not found",
            status_code=404
        )


@app.route(route="upload", methods=["POST"])
def upload_image(req: func.HttpRequest) -> func.HttpResponse:
    """
    Handle image upload for 3D mesh generation.
    Accepts multipart/form-data with an image file.
    """
    try:
        # Get the uploaded file
        file = req.files.get('image')
        
        if not file:
            # Try to get from body as base64
            try:
                body = req.get_json()
                image_data = body.get('image')
                filename = body.get('filename', 'uploaded_image.jpg')
            except (ValueError, KeyError):
                return func.HttpResponse(
                    json.dumps({"error": "No image provided"}),
                    mimetype="application/json",
                    status_code=400
                )
        else:
            filename = file.filename
            image_data = base64.b64encode(file.read()).decode('utf-8')
        
        # In a real implementation, this would:
        # 1. Save the image to Azure Blob Storage
        # 2. Trigger the 3D mesh generation pipeline
        # 3. Return a job ID for status tracking
        
        response_data = {
            "status": "success",
            "message": "Image uploaded successfully",
            "filename": filename,
            "job_id": f"mesh_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            "estimated_time": "30 seconds",
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z"
        }
        
        return func.HttpResponse(
            json.dumps(response_data, indent=2),
            mimetype="application/json",
            status_code=200
        )
        
    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=500
        )


@app.route(route="generate", methods=["POST"])
def generate_mesh(req: func.HttpRequest) -> func.HttpResponse:
    """
    Generate 3D mesh from uploaded image.
    This is a placeholder for the actual ML pipeline.
    """
    try:
        body = req.get_json()
        job_id = body.get('job_id')
        
        if not job_id:
            return func.HttpResponse(
                json.dumps({"error": "job_id is required"}),
                mimetype="application/json",
                status_code=400
            )
        
        # Placeholder response - in production this would:
        # 1. Check job status
        # 2. Return mesh data or processing status
        
        response_data = {
            "status": "completed",
            "job_id": job_id,
            "mesh": {
                "format": "obj",
                "vertices": 1024,
                "faces": 2048,
                "download_url": f"/api/download/{job_id}"
            },
            "processing_time": "28.5 seconds",
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z"
        }
        
        return func.HttpResponse(
            json.dumps(response_data, indent=2),
            mimetype="application/json",
            status_code=200
        )
        
    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=500
        )


@app.route(route="meshify")
def meshify_main(req: func.HttpRequest) -> func.HttpResponse:
    """
    Main endpoint for Meshify3D Azure Function.
    Returns information about the Meshify3D service.
    """
    response_data = {
        "service": "Meshify3D",
        "version": "1.0.0",
        "status": "running",
        "description": "Meshify3D uses deep learning to convert 2D images into detailed 3D models",
        "features": [
            "2D to 3D conversion",
            "Key feature extraction and matching",
            "Geometry reconstruction",
            "Depth estimation",
            "Texture mapping"
        ],
        "applications": [
            "Design",
            "AR/VR",
            "Digital Art",
            "3D Printing"
        ],
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z"
    }
    
    return func.HttpResponse(
        json.dumps(response_data, indent=2),
        mimetype="application/json",
        status_code=200
    )


@app.route(route="health")
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    """
    Health check endpoint.
    Returns the health status of the function app.
    """
    health_data = {
        "status": "healthy",
        "service": "Meshify3D",
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z"
    }
    
    return func.HttpResponse(
        json.dumps(health_data, indent=2),
        mimetype="application/json",
        status_code=200
    )


@app.route(route="info")
def get_info(req: func.HttpRequest) -> func.HttpResponse:
    """
    Information endpoint.
    Returns detailed information about the Meshify3D API.
    """
    # Get optional name parameter
    name = req.params.get('name')
    if not name:
        try:
            req_body = req.get_json()
            name = req_body.get('name')
        except ValueError:
            name = None
    
    info_data = {
        "message": f"Welcome to Meshify3D{', ' + name if name else ''}!",
        "endpoints": {
            "/api/meshify": "Main service endpoint - Returns service information",
            "/api/health": "Health check endpoint - Returns service health status",
            "/api/info": "Information endpoint - Returns API documentation"
        },
        "documentation": "https://github.com/Byte-Bonded/meshify3D",
        "contact": "For support, please visit our GitHub repository",
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z"
    }
    
    return func.HttpResponse(
        json.dumps(info_data, indent=2),
        mimetype="application/json",
        status_code=200
    )


@app.route(route="chat", methods=["POST"])
def chat_endpoint(req: func.HttpRequest) -> func.HttpResponse:
    """
    Multimodal chat endpoint for medical scan analysis.

    Accepts JSON body:
    {
        "message": "What fractures do you see?",
        "images": [                             // optional
            {"data": "<base64>", "mime_type": "image/png"}
        ],
        "pipeline_output_dir": "/path/to/output", // optional
        "session_id": "abc123"                    // optional, for multi-turn
    }

    Returns:
    {
        "response": "Based on the scan data...",
        "session_id": "abc123",
        "context_loaded": true,
        "images_processed": 2
    }
    """
    try:
        body = req.get_json()
    except ValueError:
        return func.HttpResponse(
            json.dumps({"error": "Request body must be valid JSON"}),
            mimetype="application/json",
            status_code=400,
        )

    message = body.get("message", "").strip()
    if not message:
        return func.HttpResponse(
            json.dumps({"error": "message field is required"}),
            mimetype="application/json",
            status_code=400,
        )

    images_b64 = body.get("images", [])
    pipeline_dir = body.get("pipeline_output_dir")
    session_id = body.get("session_id")

    try:
        # ---- Build structured context from pipeline outputs ----
        context = ""
        if pipeline_dir and os.path.isdir(pipeline_dir):
            from rag.pipeline_context import load_patient_context
            context = load_patient_context(pipeline_dir, include_model_info=True)

        # ---- Choose provider: vision (if images) or text-only ----
        gemini_key = os.environ.get("GEMINI_API_KEY")

        if gemini_key:
            if images_b64:
                from llm.gemini_vision import GeminiVisionProvider
                provider = GeminiVisionProvider()
                answer = provider.ask_with_base64_images(message, images_b64, context)
            else:
                from llm.gemini_vision import GeminiVisionProvider
                provider = GeminiVisionProvider()
                answer = provider.ask(message, context)
        else:
            # Fallback: return context + a note that no LLM key is configured
            answer = (
                "LLM provider is not configured (set GEMINI_API_KEY). "
                "Here is the pipeline context:\n\n" + (context or "No pipeline data available.")
            )

        response_data = {
            "response": answer,
            "session_id": session_id or f"session_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            "context_loaded": bool(context),
            "images_processed": len(images_b64),
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        }

        return func.HttpResponse(
            json.dumps(response_data, indent=2),
            mimetype="application/json",
            status_code=200,
        )

    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=500,
        )


@app.route(route="chat/render", methods=["POST"])
def chat_render_endpoint(req: func.HttpRequest) -> func.HttpResponse:
    """
    Render mesh views and analyze with VLM in one call.

    Accepts JSON body:
    {
        "message": "Describe the C5 vertebra mesh",
        "mesh_path": "/path/to/mesh.ply",
        "volume_path": "/path/to/volume.nii.gz",  // optional
        "views": ["anterior", "lateral_right", "isometric"],
        "pipeline_output_dir": "/path/to/output"
    }
    """
    try:
        body = req.get_json()
    except ValueError:
        return func.HttpResponse(
            json.dumps({"error": "Request body must be valid JSON"}),
            mimetype="application/json",
            status_code=400,
        )

    message = body.get("message", "").strip()
    mesh_path = body.get("mesh_path")
    volume_path = body.get("volume_path")
    views = body.get("views", ["anterior", "lateral_right", "isometric"])
    pipeline_dir = body.get("pipeline_output_dir")

    if not message:
        return func.HttpResponse(
            json.dumps({"error": "message field is required"}),
            mimetype="application/json",
            status_code=400,
        )

    try:
        from rag.mesh_renderer import MeshSnapshotRenderer
        from rag.pipeline_context import load_patient_context

        renderer = MeshSnapshotRenderer()
        all_images_b64 = []

        # Render mesh views
        if mesh_path and os.path.exists(mesh_path):
            mesh_images = renderer.render_mesh_to_base64(mesh_path, views)
            all_images_b64.extend(mesh_images)

        # Render CT slices
        if volume_path and os.path.exists(volume_path):
            ct_images = renderer.render_ct_slices_to_base64(volume_path, num_slices=3)
            all_images_b64.extend(ct_images)

        # Load pipeline context
        context = ""
        if pipeline_dir and os.path.isdir(pipeline_dir):
            context = load_patient_context(pipeline_dir)

        # Call VLM
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not gemini_key:
            return func.HttpResponse(
                json.dumps({"error": "GEMINI_API_KEY not configured"}),
                mimetype="application/json",
                status_code=500,
            )

        from llm.gemini_vision import GeminiVisionProvider
        provider = GeminiVisionProvider()
        answer = provider.ask_with_base64_images(message, all_images_b64, context)

        response_data = {
            "response": answer,
            "views_rendered": [img["view_name"] for img in all_images_b64],
            "context_loaded": bool(context),
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        }

        return func.HttpResponse(
            json.dumps(response_data, indent=2),
            mimetype="application/json",
            status_code=200,
        )

    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=500,
        )
