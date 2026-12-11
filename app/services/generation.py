from app.config import settings


def build_prompt(question, context, tokenizer):

    context_text = "\n\n".join(context)

    message = [
        {
            "role": "system",
            "content": "أجب على الاسئلة باستخدام النصوص وبشكل مختصر واذا لم تكن هناك اجابه قل لا يوجد معلومات كافيه "
        },
        {
            "role": "user",
            "content": f"النصوص:\n{context_text}\n\nالسؤال:\n{question}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True
    )

    return prompt


def generate_answer(prompt, tokenizer, model):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=settings.max_new_tokens,
        do_sample=False
    )

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer