with open('outputs/raw/llama/llama_distinguished_author_multi_run02.json', 'rb') as f:
    data = f.read()
idx = data.find(b'Garc')
print(data[idx:idx+30])