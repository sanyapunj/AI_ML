import streamlit as st
import torch
from diffusers import StableDiffusionPipeline
import io

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="✨ Text to Image Generator",
    page_icon="🎨",
    layout="centered"
)

# ---------------------------
# Custom CSS (more intense pink theme)
# ---------------------------
st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(135deg, #f48fb1, #f06292);
        color: #3a3a3a;
    }
    h1, h2, h3 {
        text-align: center;
        color: #3a3a3a;
    }
    .stTextInput > div > div > input {
        background-color: #ffffff;
        color: #000000;
        border-radius: 12px;
        border: 2px solid #e91e63;
    }
    .stButton > button {
        background: linear-gradient(90deg, #ec407a, #d81b60);
        color: white;
        font-size: 18px;
        border-radius: 14px;
        padding: 0.7em 2em;
        border: none;
        box-shadow: 0px 4px 10px rgba(216, 27, 96, 0.4);
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #d81b60, #ec407a);
        box-shadow: 0px 6px 14px rgba(216, 27, 96, 0.6);
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# Title
# ---------------------------
st.title("🎨 AI Text-to-Image Generator")
st.markdown(
    "<h3>Describe it. Watch it bloom into art ✨</h3>",
    unsafe_allow_html=True
)

# ---------------------------
# Load model (cached)
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32
    )
    pipe = pipe.to("cpu")
    return pipe

# ---------------------------
# Session state
# ---------------------------
if "image" not in st.session_state:
    st.session_state.image = None

# ---------------------------
# User input
# ---------------------------
prompt = st.text_input(
    "📝 Enter your image description:",
    placeholder="A cozy cabin in the snow, illustration style"
)

generate_button = st.button("🚀 Generate Image")

# ---------------------------
# Image generation
# ---------------------------
if generate_button and prompt.strip():
    with st.spinner("🧠 Creating magic… please wait 🎨"):
        pipe = load_model()
        image = pipe(
            prompt,
            height=512,
            width=512,
            num_inference_steps=25
        ).images[0]

    st.session_state.image = image
    st.success("✅ Image generated successfully!")

elif generate_button:
    st.warning("⚠️ Please enter a prompt before generating.")

# ---------------------------
# Display image + download button
# ---------------------------
if st.session_state.image is not None:
    st.image(
        st.session_state.image,
        caption="Generated Image",
        use_container_width=True
    )

    # Convert image to bytes for download
    buf = io.BytesIO()
    st.session_state.image.save(buf, format="PNG")
    byte_im = buf.getvalue()

    st.download_button(
        label="⬇️ Download Image",
        data=byte_im,
        file_name="generated_image.png",
        mime="image/png"
    )

# ---------------------------
# Footer
# ---------------------------
st.markdown(
    """
    <hr>
    <p style="text-align:center;">
    Built with ❤️ using your imagination
    </p>
    """,
    unsafe_allow_html=True
)
