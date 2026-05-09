# app.py
# Storytelling application for kids (3-10 years old)
# Uses Hugging Face Transformers pipeline
#
# Functions:
#   img2text(url)         - image to caption
#   text2story(text)      - caption to short story
#   text2audio(story_text)- story to audio
#
# Main part: Streamlit UI

import streamlit as st
from transformers import pipeline
from PIL import Image

# ---------- img2text ----------
def img2text(uploaded_image):
    """
    Takes an image (PIL Image) and returns a caption.
    Model: Salesforce/blip-image-captioning-base (public, no token needed)
    """
    # Load the image-to-text pipeline
    image_to_text_model = pipeline("image-to-text",
                                   model="Salesforce/blip-image-captioning-base")
    # Generate the caption
    text = image_to_text_model(uploaded_image)[0]["generated_text"]
    return text

# ---------- text2story ----------
def text2story(caption):
    """
    Takes a caption string and returns a short, child-friendly story (50-100 words).
    Model: roneneldan/TinyStories-33M (public, no token needed)
    """
    # Create a simple prompt that the model works well with
    prompt = f"Once upon a time, there was {caption}. "

    # Load the story generation pipeline
    story_generator = pipeline("text-generation",
                               model="roneneldan/TinyStories-33M")

    # Generate the story
    story_output = story_generator(prompt,
                                   max_length=200,
                                   do_sample=True,
                                   temperature=0.8,
                                   truncation=True)[0]["generated_text"]

    # Remove the prompt to keep only the story
    story = story_output[len(prompt):].strip()

    # Trim to roughly 100 words if needed
    words = story.split()
    if len(words) > 100:
        story = " ".join(words[:100]) + "."
    return story

# ---------- text2audio ----------
def text2audio(story_text):
    """
    Converts story text into an audio array and sampling rate.
    Model: Matthijs/mms-tts-eng (public)
    """
    # Load the text-to-audio pipeline
    audio_generator = pipeline("text-to-audio",
                               model="Matthijs/mms-tts-eng")
    # Generate speech
    speech_output = audio_generator(story_text)
    audio_array = speech_output["audio"]
    sampling_rate = speech_output["sampling_rate"]
    return audio_array, sampling_rate

# ---------- Main Streamlit UI ----------
def main():
    st.set_page_config(page_title="📸 Storyteller for Kids", page_icon="📖")
    st.title("📸 Storyteller for Kids")
    st.write("Upload an image and I'll create a little story and read it aloud!")

    uploaded_file = st.file_uploader("Choose an image...",
                                     type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the image
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Your picture", use_container_width=True)

        # Step 1: Image to caption
        with st.spinner("Looking at the picture..."):
            caption = img2text(image)
        st.subheader("What I see:")
        st.write(caption)

        # Step 2: Caption to story
        with st.spinner("Writing a fun story..."):
            story = text2story(caption)
        st.subheader("Your story:")
        st.write(story)

        # Step 3: Story to audio
        with st.spinner("Creating audio..."):
            audio_array, sample_rate = text2audio(story)
        st.subheader("Listen:")
        st.audio(audio_array, sample_rate=sample_rate)

if __name__ == "__main__":
    main()