// Only the parts of Transformers.js that Whisper needs.
import { env } from './node_modules/@huggingface/transformers/src/env.js';
import { WhisperForConditionalGeneration } from './node_modules/@huggingface/transformers/src/models/whisper/modeling_whisper.js';
import { WhisperTokenizer } from './node_modules/@huggingface/transformers/src/models/whisper/tokenization_whisper.js';
import { WhisperProcessor } from './node_modules/@huggingface/transformers/src/models/whisper/processing_whisper.js';
import { AutomaticSpeechRecognitionPipeline } from './node_modules/@huggingface/transformers/src/pipelines/automatic-speech-recognition.js';
import { MODEL_TYPES, MODEL_TYPE_MAPPING, MODEL_NAME_TO_CLASS_MAPPING, MODEL_CLASS_TO_NAME_MAPPING } from './node_modules/@huggingface/transformers/src/models/modeling_utils.js';

const NAME = 'WhisperForConditionalGeneration';
MODEL_TYPE_MAPPING.set(NAME, MODEL_TYPES.Seq2Seq);
MODEL_CLASS_TO_NAME_MAPPING.set(WhisperForConditionalGeneration, NAME);
MODEL_NAME_TO_CLASS_MAPPING.set(NAME, WhisperForConditionalGeneration);
export { env };
export async function pipeline(task, name, options) {
    const [model, tokenizer, processor] = await Promise.all([
        WhisperForConditionalGeneration.from_pretrained(name, options), WhisperTokenizer.from_pretrained(name), WhisperProcessor.from_pretrained(name)]);
    return new AutomaticSpeechRecognitionPipeline({ task, model, tokenizer, processor });
}
