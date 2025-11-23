import 'cheerio'
import { CheerioWebBaseLoader } from '@langchain/community/document_loaders/web/cheerio'

import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters'

import 'dotenv/config'
import { AlibabaTongyiEmbeddings } from '@langchain/community/embeddings/alibaba_tongyi'
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory'
import { Annotation } from '@langchain/langgraph'
import { ChatDeepSeek } from '@langchain/deepseek'
import { pull } from 'langchain/hub'
import { StateGraph } from '@langchain/langgraph'

// Load and chunk contents of blog
const pTagSelector = 'p'
const cheerioLoader = new CheerioWebBaseLoader(
  'https://docs.expo.dev/',
  {
    selector: pTagSelector,
  }
)
const docs = await cheerioLoader.load()
// console.assert(docs.length === 1)
// console.log(`Total characters: ${docs[0].pageContent.length}`)

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  })
  const allSplits = await splitter.splitDocuments(docs)
  console.log('allSplits.length:', allSplits.length)

  const embeddings = new AlibabaTongyiEmbeddings({})
const vectorStore = new MemoryVectorStore(embeddings)
await vectorStore.addDocuments(allSplits)

const llm = new ChatDeepSeek({
    model: 'deepseek-chat',
    temperature: 0,
    // other params...
  })

  const StateAnnotation = Annotation.Root({
    question: Annotation, // 用户输入的问题
    context: Annotation,  // 从 vectorStore 中检索出来的结果
    answer: Annotation,   // 最终输入给用户的结果
  })
  
  const retrieve = async (state) => {
    console.log('retrieve... question: ', state.question)
    const retrievedDocs = await vectorStore.similaritySearch(state.question)
    return { context: retrievedDocs }
  }

  // 从 langChain hub 中获取 promptTemplate
const promptTemplate = await pull('rlm/rag-prompt')
// console.log('promptTemplate ', promptTemplate)

const generate = async (state) => {
  console.log('generate... context: ', state.context.length)
  const docsContent = state.context.map((doc) => doc.pageContent).join('\n')
  const messages = await promptTemplate.invoke({
    question: state.question,
    context: docsContent,
  })
  const response = await llm.invoke(messages)
  return { answer: response.content }
}

const graph = new StateGraph(StateAnnotation)
  .addNode('retrieve', retrieve)
  .addNode('generate', generate)
  .addEdge('__start__', 'retrieve')
  .addEdge('retrieve', 'generate')
  .addEdge('generate', '__end__')
  .compile()

  let inputs = { question: '怎么Deploy from CLI?' }
const result = await graph.invoke(inputs)
console.log('res ', result.answer)