from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

chat_history_ids = None

# max_new_tokens=500,
# temperature=0.1,
# top_p=0.9,



while True:
    user_input = input("User: ")
    if user_input.lower() == "\\q":
        break
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt") # Доклеюємо спеціальний токен, що показує завершення тексту
    #1
    # bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) \
    # if chat_history_ids is not None else new_input_ids # (Один рядок з верхнім) Перший параметр(chat_history_ids)-список того, що передаватимемо; new_input_ids - токенізований текст; dim - виміри \ - перенесення на новий рядок
    #2
    bot_input_ids = new_input_ids
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1_000_000,
        pad_token_id=tokenizer.eos_token_id,
        temperature=0.9,
    )

    # Фреймворк transformers дозволяє однаково працювати з різними моделями

    # Відповідь бота:
    #1
    # bot_reply = tokenizer.decode(chat_history_ids[:,bot_input_ids.shape[-1]:][0],skip_special_tokens=True)
    #2
    bot_reply = tokenizer.decode(chat_history_ids[:,bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print("Bot: ", bot_reply)
    chat_history_ids = None

# chat_history_ids = model.generate(
#         bot_input_ids,
#         max_length=1_000_000,
#         pad_token_id=tokenizer.eos_token_id
#     )




