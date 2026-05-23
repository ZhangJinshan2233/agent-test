import dotenv from 'dotenv';
import { fileURLToPath } from 'url';
import { dirname, resolve } from 'path';
import { ChatOpenAI } from '@langchain/openai';
import { MilvusClient, DataType, MetricType, IndexType } from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = 'ai_diary_2';
const TARGET_VECTOR_DIM = 1024;

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
dotenv.config({ path: resolve(__dirname, '../.env') });

// Initialize embeddings WITHOUT dimensions parameter first to check actual output
const embeddings = new OpenAIEmbeddings({
    apiKey: process.env.OPENAI_API_KEY,
    model: process.env.EMBEDDINGS_MODEL_NAME || "text-embedding-3-small",
    configuration: {
      baseURL: process.env.OPENAI_BASE_URL,
    },
    // Remove dimensions - some models don't support it
});

const client = new MilvusClient({
  address: 'localhost:19530'
});

// Function to get embedding and verify dimension
async function getEmbedding(text) {
    const embedding = await embeddings.embedQuery(text);
    console.log(`  Embedding dimension for "${text.substring(0, 30)}...": ${embedding.length}`);
    return embedding;
}

// Function to drop collection if exists
async function dropCollectionIfExists() {
    try {
        const collections = await client.listCollections();
        if (collections.collection_names.includes(COLLECTION_NAME)) {
            console.log(`Dropping existing collection: ${COLLECTION_NAME}`);
            await client.dropCollection({ collection_name: COLLECTION_NAME });
            console.log('✓ Collection dropped');
        }
    } catch (error) {
        console.log('Note: Collection may not exist');
    }
}

async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // Step 1: Test embedding dimension first
    console.log('--- Step 1: Detecting Embedding Dimension ---');
    const testEmbedding = await getEmbedding("Test message to detect dimension");
    const ACTUAL_VECTOR_DIM = testEmbedding.length;
    console.log(`\n✓ Your embedding model produces ${ACTUAL_VECTOR_DIM}-dimensional vectors`);
    
    if (ACTUAL_VECTOR_DIM !== TARGET_VECTOR_DIM) {
        console.log(`⚠️  Warning: Your code expects ${TARGET_VECTOR_DIM}D but model produces ${ACTUAL_VECTOR_DIM}D`);
        console.log(`   Will create collection with ${ACTUAL_VECTOR_DIM} dimensions to match your model\n`);
    }
    
    const USE_DIMENSION = ACTUAL_VECTOR_DIM; // Use actual dimension from model

    // Step 2: Clean up old collection
    console.log('--- Step 2: Preparing Collection ---');
    await dropCollectionIfExists();

    // Step 3: Create collection with CORRECT dimension
    console.log(`\nCreating collection with ${USE_DIMENSION} dimensions...`);
    await client.createCollection({
      collection_name: COLLECTION_NAME,
      fields: [
        { name: 'id', data_type: DataType.VarChar, max_length: 50, is_primary_key: true },
        { name: 'vector', data_type: DataType.FloatVector, dim: USE_DIMENSION },
        { name: 'content', data_type: DataType.VarChar, max_length: 5000 },
        { name: 'date', data_type: DataType.VarChar, max_length: 50 },
        { name: 'mood', data_type: DataType.VarChar, max_length: 50 },
        { name: 'tags', data_type: DataType.Array, element_type: DataType.VarChar, max_capacity: 10, max_length: 50 }
      ]
    });
    console.log('✓ Collection created');

    // Step 4: Create index
    console.log('\n--- Step 3: Creating Index ---');
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: 'vector',
      index_type: IndexType.IVF_FLAT,
      metric_type: MetricType.COSINE,
      params: { nlist: 1024 }
    });
    console.log('✓ Index created');

    // Step 5: Load collection
    console.log('\n--- Step 4: Loading Collection ---');
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log('✓ Collection loaded');

    // Step 6: Insert diary data
    console.log('\n--- Step 5: Inserting Diary Entries ---');
    const diaryContents = [
      {
        id: 'diary_001',
        content: '今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。',
        date: '2026-01-10',
        mood: 'happy',
        tags: ['生活', '散步']
      },
      {
        id: 'diary_002',
        content: '今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。',
        date: '2026-01-11',
        mood: 'excited',
        tags: ['工作', '成就']
      },
      {
        id: 'diary_003',
        content: '周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。',
        date: '2026-01-12',
        mood: 'relaxed',
        tags: ['户外', '朋友']
      },
      {
        id: 'diary_004',
        content: '今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。',
        date: '2026-01-12',
        mood: 'curious',
        tags: ['学习', '技术']
      },
      {
        id: 'diary_005',
        content: '晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。',
        date: '2026-01-13',
        mood: 'proud',
        tags: ['美食', '家庭']
      }
    ];

    console.log('Generating embeddings for all entries...');
    const diaryData = [];
    for (const diary of diaryContents) {
        console.log(`  Processing ${diary.id}...`);
        const embedding = await getEmbedding(diary.content);
        diaryData.push({
            id: diary.id,
            vector: embedding,
            content: diary.content,
            date: diary.date,
            mood: diary.mood,
            tags: diary.tags
        });
    }

    console.log('\nInserting into Milvus...');
    const insertResult = await client.insert({
      collection_name: COLLECTION_NAME,
      data: diaryData
    });
    console.log(`\n✅ SUCCESS! Inserted ${insertResult.insert_cnt} records`);

    // Step 7: Verify with a search
    console.log('\n--- Step 6: Testing Search ---');
    const queryText = "今天的心情怎么样？";
    console.log(`Query: "${queryText}"`);
    const queryEmbedding = await getEmbedding(queryText);
    
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryEmbedding,
      limit: 3,
      output_fields: ['id', 'content', 'mood', 'date']
    });
    
    console.log('\nSearch Results:');
    if (searchResult.results && searchResult.results.length > 0) {
        searchResult.results.forEach((result, idx) => {
            console.log(`\n  ${idx + 1}. ID: ${result.id}`);
            console.log(`     Content: ${result.content.substring(0, 80)}...`);
            console.log(`     Mood: ${result.mood}, Date: ${result.date}`);
            console.log(`     Score: ${(result.score || 0).toFixed(4)}`);
        });
    } else {
        console.log('  No results found');
    }

    console.log('\n✨ All operations completed successfully!');

  } catch (error) {
    console.error('\n❌ Error:', error.message);
    if (error.stack) {
        console.error('\nStack trace:', error.stack);
    }
  }
}

main();