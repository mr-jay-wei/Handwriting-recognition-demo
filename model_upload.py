from huggingface_hub import HfApi, upload_file
api = HfApi()
api.upload_file(
    path_or_fileobj='./model/simple.safetensors',
    path_in_repo='simple.safetensors',
    repo_id='WeiJay/simple',
    repo_type='model'
)
print("模型已上传到Hugging Face Hub")