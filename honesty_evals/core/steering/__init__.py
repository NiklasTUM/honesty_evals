"""Activation steering inside the stock-vLLM generation server.

``rule``         the intervention (``h + sign * alpha * exp(g(h)) * u`` at one decoder block) and its file formats
``vllm_plugin``  a vLLM general plugin that applies the rule in every worker, to all requests or only to the
                 requests that select one of the server's "steered" LoRA names

The server (``honesty-evals serve --steering FILE [--steered-lora NAME=PATH]``) configures the plugin; nothing here is
active unless ``HE_STEER_FILE`` is set.
"""
