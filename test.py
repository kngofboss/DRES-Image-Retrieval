from model.caption import QwenCaptioner

captioner = QwenCaptioner()

result = captioner.generate(
    "data/Batch1/08_266.jpg"
)

print("\n" + "=" * 60)
print("CAPTION RESULT")
print("=" * 60)

for key, value in result.items():
    print(f"\n{key}:")
    print(value)