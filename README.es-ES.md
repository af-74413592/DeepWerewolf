

#   Guía de Configuración del Caso de Entrenamiento Agentic-RL para el Juego de Lobo en Chino
#### Modelo 8B https://huggingface.co/haowu11/DeepWereWolf-Qwen3-8B-Grpo-Agentic-Chinese
#### Modelo 32B https://huggingface.co/haowu11/DeepWereWolf-Qwen3-32B-Grpo-Agentic-Chinese
####################################################################
### Información de Versiones del Framework
#### - agent-lightning:  commit: 5724f63cfc75bcc2f4fb56958ef384d307717c18 | date: Sep 13, 2025 (o instale este repositorio directamente con pip install -e .)
#### - AgentScope:        commit: 458e8eedc94bba89bc3e4c6756e35fb4defbc0ac | date: Sep 15, 2025 (hasta la fecha 2025-9-30, la versión v1.0.4 se probó sin conflictos de API)
#### - VERL:              version: v0.5.0
#### - VLLM:              version: v0.10.2  (el entrenamiento con backend sglang es más estable y menos propenso a colapsos; puede consultar la rama de sglang, pero el entrenamiento de 32B con sglang a veces falla, por lo que debe tener en cuenta reiniciar)
#### - flash-attn         version: v2.8.3
### Enlaces a Repositorios Relacionados
#### - Sitio oficial de agent-lightning: https://github.com/microsoft/agent-lightning
#### - Sitio oficial de AgentScope:     https://github.com/agentscope-ai/agentscope
#### - Versión modificada para Lobo en Chino:    https://github.com/af-74413592/agentscope
####################################################################
### Conjunto de Datos: Puede generar datos con fake-data.py o descargar directamente train.parquert de gsm8k. Solo actúa como un iterador
####################################################################
### 1. Scripts de Ejecución Principal
1. **Ruta del script de entrenamiento**  
   `example/werewolf/train.sh` o train-fsdp2.sh ambos son válidos

2. **Comando de inicio del cliente**  
   `python werewolf_agent.py`

### 2. Ubicaciones de Modificación en el Código Fuente de agent-lightning (Cambios Principales) (Puede clonar este repositorio directamente con git)
#### 2.0 Agregar implementación en examples/werewolf
#### 2.1 Comentar la lógica de exportación de Triplet (para evitar sobrescritura)
- Ruta del archivo: `agentlightning/runner.py`  
- Ubicación de modificación: Línea 115  
- Código original (comentar):
  ```python
  if trace_spans: 
          triplets = self.triplet_exporter.export(trace_spans)
        ```

#### 2.2 Modificar la construcción de la lista de Trace (línea 338 de agentlightning/verl/daemon.py):

```
trace_list = [
                {"prompt_ids": t.prompt.get("token_ids", []), "response_ids": t.response.get("token_ids", []), "reward": t.reward}
                for t in rollout.triplets
            ]
```
#### 2.3 Corregir la lógica de extracción del Reward (línea 418):

Código original (comentar):

```
reward_list.append(sample_info["reward"])
```

Nuevo código (reemplazar con):

```
reward_list.append(trace["reward"])
```
#### Línea 298 de agentlightning/verl/trainer.py: Se comentó la primera función val
```
        # if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
        #     val_metrics = self._validate()
        #     assert val_metrics, f"{val_metrics=}"
        #     pprint(f"Initial validation metrics: {val_metrics}")
        #     logger.log(data=val_metrics, step=self.global_steps)
        #     if self.config.trainer.get("val_only", False):
        #         return
```


### Otras Modificaciones
#### Se agregó lógica de reintento en agentlightning/runner.py
#### Límite manual de rollout y límite máximo de tokens; puede descomentar esta sección de código según sea necesario

```
result = await rollout_method(task.input, task.rollout_id, resources_update.resources)
valid_result = [t for t in result if len(t.prompt.get("token_ids")) + len(t.response.get("token_ids")) <= 10000]
if len(valid_result) > 64:
   #降低最大rollout
   import random
   new_result = random.sample(valid_result, 64)
else:
   new_result = valid_result
# rollout_obj = self._to_rollout_object(result, task.rollout_id)
rollout_obj = self._to_rollout_object(new_result, task.rollout_id)
```

#### agentlightning/daemon.py
```
if n_transition == 0:
        raise Exception("Empty transitions !!!!!!!")
```

#### examples/werewolf/werewolf_agent.py
```
import random
    if random.random() < 0.8:
        agent = ReActAgent(
            name=name,
            sys_prompt=Prompts.system_prompt,
            model=OpenAIChatModel(
                model_name=llm.model,
                client_args={"base_url": llm.endpoint},
                api_key="xxx",
                stream=False,
            ),
            # formatter=DashScopeMultiAgentFormatter(),
            formatter=OpenAIMultiAgentFormatter(),
        )
    else:
        agent = ReActAgent(
            name=name,
            sys_prompt=Prompts.system_prompt.format(
                player_name=name,
                guidance=getattr(Prompts, f"notes_{role}"),
            ),
            model=DashScopeChatModel(
                model_name="qwen3-max-preview",
                api_key=os.environ["DASHSCOPE_API_KEY"],
                enable_thinking=True,
            ),
            formatter=DashScopeMultiAgentFormatter(),
        )
```
Esta sección de la función introduce una API de modelo externo para entrenamiento adversarial. También puede comentarla para usar únicamente el cliente vllm, como se muestra a continuación:
```
agent = ReActAgent(
   name=name,
   sys_prompt=Prompts.system_prompt,
   model=OpenAIChatModel(
       model_name=llm.model,
       client_args={"base_url": llm.endpoint},
       api_key="xxx",
       stream=False,
   ),
   # formatter=DashScopeMultiAgentFormatter(),
   formatter=OpenAIMultiAgentFormatter(),
)
```

```
llm_reward_system_prompt = "这里进行着一个LLM狼人杀游戏，history上下文太长就不展示了，你的职责就是判断模型的回答是否有游戏无关的胡言乱语（这里不包含<think>格式或者各种tool_call还有
