from openai import OpenAI


## calling openai api with the base url and api key.

client = OpenAI(base_url = "API KEY HERE",
                 api_key = "API KEY HERE"
                 )



completion = client.chat.completions.create(
  model="meta/llama-3.2-3b-instruct",
  messages=[{"role":"user","content":"At NVIDIA's GPU Technology Conference (GTC)..."}],
  temperature=0.2,
  top_p=0.7,
  max_tokens=1024,
  stream=True
)

for chunk in completion:
  if chunk.choices and chunk.choices[0].delta.content is not None:
    print(chunk.choices[0].delta.content, end="")

