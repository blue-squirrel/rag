import 'dotenv/config'
import { CheerioWebBaseLoader } from '@langchain/community/document_loaders/web/cheerio'
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters'
import { AlibabaTongyiEmbeddings } from '@langchain/community/embeddings/alibaba_tongyi'
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory'
import { ChatDeepSeek } from '@langchain/deepseek'

// 1. 加载网页内容
const loader = new CheerioWebBaseLoader('https://docs.expo.dev/', { selector: 'p' })
const docs = await loader.load()

// 2. 文本分割
const splits = await new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
}).splitDocuments(docs)

// 3. 创建向量存储并添加文档
const vectorStore = await MemoryVectorStore.fromDocuments(
  splits,
  new AlibabaTongyiEmbeddings({})
)

// 4. 检索并生成答案
const question = '怎么Deploy from CLI?'
const relevantDocs = await vectorStore.similaritySearch(question, 3)

const llm = new ChatDeepSeek({ model: 'deepseek-chat', temperature: 0 })
const context = relevantDocs.map(doc => doc.pageContent).join('\n\n')
const answer = await llm.invoke(
  `基于以下文档内容回答问题：\n\n${context}\n\n问题：${question}\n\n答案：`
)

console.log('答案:', answer.content)

