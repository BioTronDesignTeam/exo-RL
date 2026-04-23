from ddpg.agent import Agent
import torch

# load modules
agent = Agent(actor_learning_rate=1e-4, critic_learning_rate=1e-3, 
              input_size=4, tau=0.001, batch_size=64, layer1_size=400, layer2_size=300, num_actions=2)
agent.load_modules()
agent.actor.eval()
# using cpu is recommended for stm32 export:
agent.actor.to('cpu') 

# export actor
dummy = torch.randn(1, 4).to(agent.actor.device)
torch.onnx.export(
    agent.actor,
    dummy,
    "./exported_actor/actor.onnx",
    opset_version=11,
    input_names=['obs'],
    output_names=['action']
)