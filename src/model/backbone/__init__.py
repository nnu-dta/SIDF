from importlib import import_module

def get(args):
    model_name = args.backbone_name
    module_name = args.backbone_module
    module_name = 'model.' + 'backbone.' + module_name.lower()
    module = import_module(module_name)

    # 濡傛灉backbone_name鍖呭惈'dynamic'锛屾牴鎹甶nput_mode浼犲叆in_channels
    if 'dynamic' in model_name:
        # Map input_mode to the first patch embedding channel count.
        input_mode_channels = {
            'rgb_only': 3,
            'rgb_depth4': 7,
            'rgb_depth4_highpass': 7,
        }
        in_channels = input_mode_channels.get(args.input_mode, 7)

        # 杩斿洖涓€涓猯ambda鍑芥暟锛屽欢杩熻皟鐢ㄥ苟浼犲叆in_channels
        model_func = getattr(module, model_name)
        return lambda: model_func(in_channels=in_channels)
    else:
        return getattr(module, model_name)
