import os
import google.generativeai as genai
import argparse
import json
from PIL import Image

def review_asset(image_path: str, api_key: str):
    """
    Analyzes an image for compliance issues using the Gemini API.

    Args:
        image_path: Path to the local image file.
        api_key: Your Google API key for the Gemini API.

    Returns:
        A dictionary containing the parsed JSON response from the API,
        or None if an error occurs.
    """
    print(f"🔍 Analyzing image: {image_path}...")

    try:
        # Configure the generative AI client with your API key
        genai.configure(api_key=api_key)

        # Create the model instance
        # Using a specific model version for consistency
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        
        # Open the image file
        img = Image.open(image_path)

        # The detailed system prompt instructing the AI on its role and output format
        system_prompt = """
You are an expert Asset Compliance Reviewer for Shutterstock. Your task is to analyze an image for commercial use compliance.

1.  **Identify Issues**: Find and list all potential compliance issues. For each issue, provide:
    - 'issueType': One of 'Logo/Trademark', 'Recognizable Face', 'Copyrighted Artwork', 'Sensitive Content', or 'Other'.
    - 'description': A brief explanation of the specific issue.
    - 'boundingBox': The normalized coordinates [ymin, xmin, ymax, xmax].

2.  **Create a Review Summary**: After listing issues, provide a review object containing:
    - 'summary': A concise summary for the internal reviewer.
    - 'recommendation': One of 'Approve', 'Review Required', or 'Reject'.
    - 'contributorFeedback': A polite, constructive message for the image contributor. If there are issues, explain what needs to be fixed. If there are no issues, provide a simple approval message.

Format your entire response as a single, valid JSON object.
"""

        # The user prompt part of the request
        user_prompt = "Review this image for Shutterstock commercial compliance."
        
        # Send the request to the model
        response = model.generate_content(
            [system_prompt, user_prompt, img],
            generation_config=genai.types.GenerationConfig(
                response_mime_type="application/json"
            )
        )

        # Parse and return the JSON response
        report = json.loads(response.text)
        return report

    except FileNotFoundError:
        print(f"❌ ERROR: The file was not found at {image_path}")
        return None
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        return None

def main():
    """Main function to parse arguments and run the reviewer."""
    parser = argparse.ArgumentParser(description="AI Asset Compliance Reviewer")
    parser.add_argument("image_path", help="The path to the image file you want to review.")
    args = parser.parse_args()

    # It's best practice to use environment variables for API keys
    # You can set this in your terminal: export GEMINI_API_KEY="YOUR_API_KEY"
    api_key = os.environ.get("GEMINI_API_KEY", "AIzaSyA4buALSXyzPEB6Iy8y0tj1LZTSClF9sR8")
    
    if not api_key:
        print("❌ ERROR: API key not found. Please set the GEMINI_API_KEY environment variable.")
        return

    compliance_data = review_asset(args.image_path, api_key)

    if compliance_data:
        print("\n" + "="*50)
        print("✅ Compliance Review Complete")
        print("="*50 + "\n")
        
        # Pretty-print the JSON output
        print(json.dumps(compliance_data, indent=2))
        print("\n" + "="*50 + "\n")


if __name__ == "__main__":
    main()

