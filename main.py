import speech_recognition as sr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pyttsx3

# Speech Recognition
recognizer = sr.Recognizer()

with sr.Microphone() as source:
    print("🎤 Speak now...")
    recognizer.adjust_for_ambient_noise(source)
    audio = recognizer.listen(source)

try:
    user_text = recognizer.recognize_google(audio)
    print("You said:", user_text)
except:
    print("Sorry, could not understand.")
    exit()


# Chatbot (DialoGPT)
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")


def chatbot_response(text):
    input_ids = tokenizer.encode(text + tokenizer.eos_token, return_tensors="pt")
    attention_mask = torch.ones_like(input_ids) 
    output_ids = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(
        output_ids[:, input_ids.shape[-1] :][0], skip_special_tokens=True
    )
    return response


reply = chatbot_response(user_text)
print("🤖 Bot:", reply)

# Text-to-Speech
engine = pyttsx3.init()
engine.say(reply)
engine.runAndWait()
