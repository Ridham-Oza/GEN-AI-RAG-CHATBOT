from openai import OpenAI


## calling openai api with the base url and api key.

client = OpenAI(base_url = "https://integrate.api.nvidia.com/v1",
                 api_key = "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"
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

