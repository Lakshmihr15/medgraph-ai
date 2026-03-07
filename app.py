import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Load model
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
MODEL = "Qwen/Qwen2-0.5B-Instruct"
ADAPTER = "llm/lora-adapter"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto"
)
model = PeftModel.from_pretrained(base, ADAPTER)
model.config.use_cache = True
model.eval()
print("Model ready!")

def answer(drug_name, question):
    prompt = f"### Medical Question:\nRegarding {drug_name}: {question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(out[0], skip_special_tokens=True)
    return response.split("### Answer:")[-1].strip()

demo = gr.Interface(
    fn=answer,
    inputs=[
        gr.Textbox(label="Drug Name", placeholder="e.g. Metformin"),
        gr.Textbox(label="Clinical Question", lines=3,
            placeholder="e.g. What diseases can this drug treat?")
    ],
    outputs=gr.Textbox(label="Clinical Answer", lines=8),
    title="🏥 MedGraph-AI: Drug Repurposing Assistant",
    description="GNN (AUC: 0.9933) + Fine-tuned Qwen2 LLM for clinical drug-disease reasoning.",
    examples=[
        ["Metformin", "What is the mechanism of action and what diseases does it treat?"],
        ["Aspirin", "What are the clinical indications for this drug?"],
        ["Imatinib", "What cancers can this drug treat and why?"]
    ]
)

demo.launch()


