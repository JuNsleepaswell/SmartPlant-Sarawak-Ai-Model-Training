import torch, timm, onnx, tensorflow as tf, os, shutil
from onnx_tf.backend import prepare

PTH_FILENAME = 'tf_efficientnetv2_s_2stage_final_model.pth'
PTH_DIRECTORY = r'D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\output\efficientnet_output\EfficientNetV2_SoftAdjustment'
model_path = os.path.join(PTH_DIRECTORY, PTH_FILENAME)

print("--- Loading PyTorch Model ---")
model = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=92)
state_dict = torch.load(model_path, map_location=torch.device('cpu'))
model.load_state_dict(state_dict.get('model', state_dict))
model.eval()

print("--- Converting to ONNX ---")
dummy_input = torch.randn(1, 3, 384, 384)
onnx_path = "efficientnet_v2_flex.onnx"
torch.onnx.export(model, dummy_input, onnx_path, export_params=True, opset_version=12,
                  do_constant_folding=True, input_names=['input'], output_names=['output'])

print("--- Converting to TensorFlow ---")
onnx_model = onnx.load(onnx_path)
tf_rep = prepare(onnx_model)
tf_model_path = "efficientnet_v2_tf_flex"
tf_rep.export_graph(tf_model_path)

print("--- Converting to TFLite with Flex Ops ---")
converter = tf.lite.TFLiteConverter.from_saved_model(tf_model_path)

converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]

tflite_model = converter.convert()
tflite_path = "efficientnet_v2_flex.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print(f"\n--- SUCCESS! ---")
print(f"Final FLEX TFLite model saved as '{tflite_path}'")

os.remove(onnx_path)
shutil.rmtree(tf_model_path)