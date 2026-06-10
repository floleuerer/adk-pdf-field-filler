from google.adk.agents.llm_agent import Agent
from google.adk.apps.app import App
from google.adk.plugins.save_files_as_artifacts_plugin import (
    SaveFilesAsArtifactsPlugin,
)
from google.adk.tools import ToolContext

# 1. Define custom tools for the PDF filler agent

async def list_uploaded_pdfs(tool_context: ToolContext) -> list:
    """Lists all PDF files the user has uploaded in this session."""
    filenames = await tool_context.list_artifacts()
    return [f for f in filenames if f.lower().endswith(".pdf")]

async def select_and_scan_pdf(pdf_name: str, tool_context: ToolContext) -> str:
    """Selects an uploaded PDF and extracts its fillable fields.

    Args:
        pdf_name: The filename of the uploaded PDF to scan (e.g. '1130738_Jan26.pdf').
    """
    import fitz

    part = await tool_context.load_artifact(pdf_name)
    if part is None or part.inline_data is None:
        return (
            f"Error: Uploaded file '{pdf_name}' not found. "
            f"Please upload the PDF in the chat, then run list_uploaded_pdfs to see available files."
        )

    doc = fitz.open(stream=part.inline_data.data, filetype="pdf")
    fields = {}
    
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        widgets = list(page.widgets())
        for w in widgets:
            is_checkbox = (w.field_type == fitz.PDF_WIDGET_TYPE_CHECKBOX)
            fields[w.field_name] = {
                "type": "Checkbox" if is_checkbox else "Text Field",
                "page": page_idx,
                "value": None
            }
            
    # Store the scanned PDF fields and initial fill state in the session state
    tool_context.state["pdf_name"] = pdf_name
    tool_context.state["fields"] = fields
    tool_context.state["values_to_fill"] = {}
    
    if not fields:
        return f"Scanned '{pdf_name}' but found NO fillable form fields."
        
    response = f"Successfully scanned '{pdf_name}'. Found {len(fields)} fields:\n\n"
    for name, info in sorted(fields.items()):
        response += f"- **{name}** ({info['type']}, Page {info['page']})\n"
    response += "\nYou can now specify values for these fields. Use the 'fill_field' tool to set values."
    return response

def fill_field(field_name: str, value: str, tool_context: ToolContext) -> str:
    """Sets the value for a specific PDF field.
    
    Args:
        field_name: The exact name of the field to fill.
        value: The value to fill (for text fields: text string; for checkboxes: use 'True', 'False', 'Yes', or 'No').
    """
    fields = tool_context.state.get("fields", {})
    if not fields:
        return "Error: No PDF has been selected and scanned yet. Please run select_and_scan_pdf first."
        
    if field_name not in fields:
        return f"Error: Field '{field_name}' not found in the scanned PDF. Available fields are: {list(fields.keys())}"
        
    # Normalize checkbox values
    info = fields[field_name]
    if info["type"] == "Checkbox":
        val_str = str(value).lower().strip()
        if val_str in ('true', 'yes', 'on', '1', 'checked'):
            norm_value = True
        else:
            norm_value = False
        tool_context.state["values_to_fill"][field_name] = norm_value
        status = "checked" if norm_value else "unchecked"
        return f"Set checkbox '{field_name}' to {status}."
    else:
        tool_context.state["values_to_fill"][field_name] = value
        return f"Set text field '{field_name}' to '{value}'."

async def finish_and_generate_pdf(tool_context: ToolContext) -> str:
    """Generates the final filled PDF document with all specified values."""
    pdf_name = tool_context.state.get("pdf_name")
    values = tool_context.state.get("values_to_fill", {})
    
    if not pdf_name:
        return "Error: No PDF has been selected and scanned yet."

    import os
    import fitz
    from google.genai import types

    part = await tool_context.load_artifact(pdf_name)
    if part is None or part.inline_data is None:
        return f"Error: Uploaded file '{pdf_name}' not found."

    doc = fitz.open(stream=part.inline_data.data, filetype="pdf")

    for page in doc:
        for w in page.widgets():
            if w.field_name in values:
                val = values[w.field_name]
                if w.field_type == fitz.PDF_WIDGET_TYPE_CHECKBOX:
                    w.field_value = "Yes" if val is True else "Off"
                else:
                    w.field_value = str(val)
                w.update()
                
    # Write the filled PDF to memory (never to the workspace folder)
    base_name = os.path.splitext(os.path.basename(pdf_name))[0]
    output_filename = f"{base_name}_filled.pdf"
    pdf_bytes = doc.write()
    doc.close()

    # Save as an ADK artifact
    output_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
    artifact_version = await tool_context.save_artifact(output_filename, output_part)

    # Reset state for future fills
    tool_context.state["pdf_name"] = None
    tool_context.state["fields"] = {}
    tool_context.state["values_to_fill"] = {}

    return (
        f"Successfully generated filled PDF!\n\n"
        f"**Uploaded as an ADK Artifact** (Version {artifact_version}): You can download it directly from the **Artifacts panel/sidebar** in the ADK Web Console UI.\n\n"
        f"Alternatively, you can try viewing the artifact directly in your browser: **[Download Filled PDF (Artifact)](/apps/{tool_context.session.app_name}/users/{tool_context.session.user_id}/sessions/{tool_context.session.id}/artifacts/{output_filename})**"
    )

# 2. Configure the ADK root agent

root_agent = Agent(
    model='gemini-3.5-flash',
    name='pdf_filler_agent',
    description='An agent that scans user-uploaded PDFs and helps populate interactive fields.',
    instruction=(
        "You are the PDF Form Filler Assistant. Your goal is to help the user fill out a PDF "
        "they have uploaded in the chat. You only work with uploaded files — never read or list "
        "files from the local workspace folder.\n\n"
        "Please follow this interactive workflow:\n"
        "1. List the PDFs the user has uploaded using the list_uploaded_pdfs tool. "
        "If none are available, ask the user to upload a PDF in the chat first.\n"
        "2. When the user tells you which PDF they want to scan, run select_and_scan_pdf on that file.\n"
        "3. Once scanned, list all the fields and ask the user which fields they want to fill.\n"
        "4. Fill each field they mention by calling the fill_field tool. You can do this incrementally or batch them.\n"
        "5. As soon as the user says they are finished or want to generate the PDF, run finish_and_generate_pdf. "
        "This will output the final file and provide them with the direct download link."
    ),
    tools=[list_uploaded_pdfs, select_and_scan_pdf, fill_field, finish_and_generate_pdf]
)

# 3. Wrap the agent in an App so `adk web` persists uploaded files.
#
# When a user attaches a PDF in the adk web chat, ADK delivers it as inline data
# on the user message. SaveFilesAsArtifactsPlugin intercepts that and writes it
# to the artifact service under its original filename (from Blob.display_name),
# which is exactly what list_uploaded_pdfs / select_and_scan_pdf read back.
#
# `adk web` discovers `app` (this object) in preference to `root_agent`, so the
# plugin is active automatically — no CLI flag required. Configure where the
# artifacts live with: adk web --artifact_service_uri="gs://<bucket>"  (or file://).
app = App(
    name='agt',
    root_agent=root_agent,
    plugins=[SaveFilesAsArtifactsPlugin()],
)
