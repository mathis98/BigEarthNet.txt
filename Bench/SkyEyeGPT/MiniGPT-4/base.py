from PIL import Image
import torch
import argparse
from minigpt4.common.registry import registry
from minigpt4.common.config import Config
from minigpt4.conversation.conversation import Conversation, SeparatorStyle, Chat


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark SkyEyeGPT Model")
    parser.add_argument("--cfg-path", default='eval_configs/minigptv2_eval.yaml',
                        help="path to configuration file.")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
             "in xxx=yyy format will be merged into config file (deprecate), "
             "change to --cfg-options instead.",
    )
    args = parser.parse_args()
    return args

args = parse_args()
cfg = Config(args)

device = 'cuda:{}'.format(args.gpu_id)
torch.set_default_dtype(torch.float16)

model_config = cfg.model_cfg
model_config.device_8bit = None
model_config.load_in_8bit = False

model_cls = registry.get_model_class(model_config.arch)
model = model_cls.from_config(model_config).to(device)

vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)

model = model.eval()

CONV_VISION = Conversation(
    system="",
    roles=(r"<s>[INST] ", r" [/INST]"),
    messages=[],
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="",
)

chat = Chat(model, vis_processor, device=device)

image = Image.open("../../GeoChat/demo_images/04133.png").convert("RGB")

chat_state = CONV_VISION.copy()
img_list = []

chat.upload_img(image, chat_state, img_list)

chat.ask("What can you see on this image?", chat_state)

chat.encode_img(img_list)

with torch.no_grad():
    answer = chat.answer(
        conv=chat_state,
        img_list=img_list,
        temperature=0.6,
        max_new_tokens=500,
        max_length=2000,
    )

print(answer[0])
