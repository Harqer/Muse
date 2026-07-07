import asyncio
import aiohttp
from bs4 import BeautifulSoup
import re
import os

urls = """
https://tinker-docs.thinkingmachines.ai/
https://tinker-docs.thinkingmachines.ai/cookbook/
https://tinker-docs.thinkingmachines.ai/cookbook/contributing/
https://tinker-docs.thinkingmachines.ai/cookbook/quickstart/
https://tinker-docs.thinkingmachines.ai/cookbook/storage/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/checkpoint_utils/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/checkpoint_utils/checkpointrecord/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/checkpoint_utils/get_last_checkpoint/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/checkpoint_utils/load_checkpoints_file/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/checkpoint_utils/save_checkpoint/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/messagecompleter/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/tinkermessagecompleter/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/tinkertokencompleter/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/tokencompleter/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/completers/tokenswithlogprobs/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/eval/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/eval/samplingclientevaluator/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/eval/trainingclientevaluator/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/alltrajectoriesfailederror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/benchmarknotfounderror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/checkpointerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/configurationerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/dataerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/dataformaterror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/datavalidationerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/evalerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/evalgradingerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/evaltimeouterror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/renderererror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/sandboxerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/tinkercookbookerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/trainingerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/weightsadaptererror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/weightsdownloaderror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/weightserror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/exceptions/weightsmergeerror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_full_finetune_lr_multiplier/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_full_finetune_param_count/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lora_lr_multiplier/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lora_lr_over_full_finetune_lr/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lora_param_count/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lr/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/model_info/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/model_info/get_model_attributes/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/model_info/get_recommended_renderer_name/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/model_info/get_recommended_renderer_names/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/model_info/modelattributes/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/comparison/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/comparisonrenderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/comparisonrendererfromchatrenderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/config/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/labeledcomparison/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/preferencemodel/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/preferencemodelbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/preferencemodelbuilderfromchatrenderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/preference/preferencemodelfromchatrenderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/get_registered_renderer_names/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/get_renderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/is_renderer_registered/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/message/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/register_renderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/rendercontext/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/renderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/trainonwhat/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/renderers/unregister_renderer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/actionextra/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/assemble_training_data/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/compute_advantages/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/env/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/envfrommessageenv/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/envgroupbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/failfast/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/messageenv/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/messagestepresult/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/problemenv/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/problemgroupbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/retryonfailure/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/rldataset/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/rldatasetbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/rollouterror/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/rolloutstrategy/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/stepresult/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/trajectory/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/trajectory_to_data/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/trajectorygroup/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/rl/transition/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/chatdatasetbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/chatdatasetbuildercommonconfig/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/config/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/fromconversationfilebuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/streamingsuperviseddatasetfromhfdataset/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/superviseddataset/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/superviseddatasetbuilder/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/supervised/superviseddatasetfromhfdataset/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/get_registered_tokenizer_names/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/get_tokenizer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/is_tokenizer_registered/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/register_tokenizer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/tokenizer_utils/unregister_tokenizer/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/build_hf_model/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/build_lora_adapter/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/download/
https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/publish_to_hf_hub/
https://tinker-docs.thinkingmachines.ai/cookbook/eval/
https://tinker-docs.thinkingmachines.ai/cookbook/eval/benchmarks-guide/
https://tinker-docs.thinkingmachines.ai/cookbook/eval/customization/
https://tinker-docs.thinkingmachines.ai/cookbook/preferences/
https://tinker-docs.thinkingmachines.ai/cookbook/preferences/dpo-guide/
https://tinker-docs.thinkingmachines.ai/cookbook/preferences/rlhf-example/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/agent-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/chat-sl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/code-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/harbor-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/math-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/multiplayer-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/preference/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/prompt-distillation/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/rubric/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/sdft/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/search-tool/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/true-thinking-score/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/verifiers-rl/
https://tinker-docs.thinkingmachines.ai/cookbook/recipes/vlm-classifier/
https://tinker-docs.thinkingmachines.ai/cookbook/rl/
https://tinker-docs.thinkingmachines.ai/cookbook/rl/rl-logging/
https://tinker-docs.thinkingmachines.ai/cookbook/supervised-learning/
https://tinker-docs.thinkingmachines.ai/support/
https://tinker-docs.thinkingmachines.ai/tinker/
https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/
https://tinker-docs.thinkingmachines.ai/tinker/models/
https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
https://tinker-docs.thinkingmachines.ai/tinker/under-the-hood/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/apifuture/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/restclient/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/serviceclient/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/trainingclient/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/apiconnectionerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/apierror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/apiresponsevalidationerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/apistatuserror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/apitimeouterror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/authenticationerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/badrequesterror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/conflicterror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/internalservererror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/notfounderror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/permissiondeniederror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/ratelimiterror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/requestfailederror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/sidecardiederror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/sidecarerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/sidecaripcerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/sidecarstartuperror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/tinkererror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/exceptions/unprocessableentityerror/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/adamparams/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/auditlogentry/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/auditlogresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/authtokenresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/checkpoint/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/checkpointarchiveurlresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/checkpointslistresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/clientconfigrequest/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/clientconfigresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/cursor/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/datum/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/encodedtextchunk/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/forwardbackwardoutput/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/getinforesponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/getservercapabilitiesresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/imageassetpointerchunk/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/imagechunk/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/loraconfig/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/modeldata/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/modelinput/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/optimstepresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/parsedcheckpointtinkerpath/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/sampledsequence/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/sampleresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/samplingparams/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsforsamplerresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/supportedmodel/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/tensordata/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/topkpromptlogprobs/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/trainingrun/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/trainingrunsresponse/
https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/weightsinforesponse/
https://tinker-docs.thinkingmachines.ai/tinker/cli/
https://tinker-docs.thinkingmachines.ai/tinker/cli/checkpoint/
https://tinker-docs.thinkingmachines.ai/tinker/cli/run/
https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/openai/
https://tinker-docs.thinkingmachines.ai/tinker/losses/
https://tinker-docs.thinkingmachines.ai/tinker/losses/cispo/
https://tinker-docs.thinkingmachines.ai/tinker/losses/cross-entropy/
https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/
https://tinker-docs.thinkingmachines.ai/tinker/losses/dro/
https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/
https://tinker-docs.thinkingmachines.ai/tinker/losses/ppo/
https://tinker-docs.thinkingmachines.ai/tutorials/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/dpo-preferences/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/multi-agent/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/prompt-distillation/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rl-hyperparams/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rlhf-pipeline/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/sequence-extension/
https://tinker-docs.thinkingmachines.ai/tutorials/advanced/sl-hyperparams/
https://tinker-docs.thinkingmachines.ai/tutorials/basics/async-patterns/
https://tinker-docs.thinkingmachines.ai/tutorials/basics/first-rl/
https://tinker-docs.thinkingmachines.ai/tutorials/basics/first-sft/
https://tinker-docs.thinkingmachines.ai/tutorials/basics/hello-tinker/
https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/custom-environment/
https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/env-and-envgroupbuilder/
https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/rl-with-config/
https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/sft-with-config/
https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/completers/
https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/evaluations/
https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/loss-functions/
https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/rendering/
https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/weights/
https://tinker-docs.thinkingmachines.ai/tutorials/deployment/export-hf/
https://tinker-docs.thinkingmachines.ai/tutorials/deployment/lora-adapter/
https://tinker-docs.thinkingmachines.ai/tutorials/deployment/opencode/
https://tinker-docs.thinkingmachines.ai/tutorials/deployment/publish-hub/
""".strip().splitlines()

def get_category(url):
    if '/rl/' in url or '/cookbook/api-reference/completers/' in url or '/cookbook/api-reference/eval/' in url or '/cookbook/api-reference/renderers/' in url or '/eval/' in url or 'recipes/agent-rl' in url or 'recipes/code-rl' in url or 'recipes/math-rl' in url or '/tutorials/cookbook-abstractions/' in url or 'advanced/rl' in url:
        return 'rl'
    if '/supervised' in url or '/preference' in url or 'advanced/sl' in url or 'advanced/dpo' in url or 'recipes/chat-sl' in url or 'recipes/distillation' in url or 'recipes/sdft' in url:
        return 'supervised'
    return 'core'

async def fetch_url(session, url):
    try:
        async with session.get(url, timeout=10) as response:
            if response.status == 200:
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                main_content = soup.find('main') or soup.find('article') or soup.find('body')
                text = main_content.get_text(separator=' ', strip=True) if main_content else ""
                # Optional: extract code blocks separately if helpful, but get_text gets it all
                return url, text
            else:
                return url, f"HTTP {response.status}"
    except Exception as e:
        return url, f"Error: {e}"

async def main():
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_url(session, url) for url in urls]
        results = await asyncio.gather(*tasks)
    
    docs = {'core': [], 'supervised': [], 'rl': []}
    for url, content in results:
        cat = get_category(url)
        docs[cat].append(f"--- URL: {url} ---\n{content}\n")
    
    os.makedirs('/home/shaolin/Muse/tinker', exist_ok=True)
    for cat, contents in docs.items():
        with open(f'/home/shaolin/Muse/tinker/docs_{cat}.txt', 'w') as f:
            f.write('\n'.join(contents))
    
    print("Scraping completed!")

if __name__ == '__main__':
    asyncio.run(main())
