
import asyncio
import json
import os
from homeassistant.components.conversation import call_gemini_cloud_api

# Simulate a typical home's state setup
mock_house_states = {
    "light.living_room": {"name": "Living Room Chandelier", "state": "on"},
    "light.kitchen_strip": {"name": "Kitchen Under-counter Light", "state": "off"},
    "switch.geyser": {"name": "Main Geyser Controller", "state": "on"}
}

async def run_test():
    prompt = "Kill the lights in the kitchen and turn off the geyser please."
    print(f"Sending prompt: '{prompt}'...")
    
    # Make sure to set your Gemini API Key in your environment variables
    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY environment variable not set.")
        return

    result = await call_gemini_cloud_api(prompt, mock_house_states)
    
    print("\n--- AI Engine Response Mapping ---")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    asyncio.run(run_test())
