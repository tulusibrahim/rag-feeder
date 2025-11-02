const xenova = require("@xenova/transformers");
const pg = require("pg");
const express = require("express");
const swaggerUi = require("swagger-ui-express");
const swaggerSpec = require("./swagger");
const app = express();
const bodyParser = require("body-parser");

app.use(bodyParser.json());
app.use(bodyParser.urlencoded({ extended: true }));

const client = new pg.Pool({
  host: "localhost",
  port: 5432,
  user: "postgres",
  password: "password",
  database: "ragdb",
});

// check db connection
client.query("SELECT content from documents", (err, res) => {
  if (err) {
    console.error("Error checking db connection", err);
  } else {
    console.log("✅ DB connection successful", res.rows);
  }
});

let embedder;
(async () => {
  console.log("Loading model...");
  embedder = await xenova.pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2"
  );
  console.log("✅ Model loaded!");
})();

app.get("/", (req, res) => {
  res.send("Hello World");
});

app.use("/api-docs", swaggerUi.serve, swaggerUi.setup(swaggerSpec));

/**
 * @swagger
 * /embed:
 *   post:
 *     summary: Embed text
 *     description: Embed text using the all-MiniLM-L6-v2 model. Accepts either a text field or a file upload.
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               text:
 *                 type: string
 *                 description: The text to embed
 *             required:
 *               - text
 *         multipart/form-data:
 *           schema:
 *             type: object
 *             properties:
 *               file:
 *                 type: string
 *                 format: binary
 *                 description: The file containing text to embed
 *     responses:
 *       200:
 *         description: The embedding vector
 *         content:
 *           application/json:
 *             schema:
 *               type: array
 *               items:
 *                 type: number
 *       500:
 *         description: Internal server error
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 error:
 *                   type: string
 *                   description: The error message
 *               required:
 *                 - error
 */
const multer = require("multer");
const { PDFParse } = require("pdf-parse");
const upload = multer({ storage: multer.memoryStorage() });

app.post("/embed", upload.single("file"), async (req, res) => {
  let text;
  let fileContent;
  if (req.file) {
    const pdf = await new PDFParse({ data: req.file.buffer });
    const pdfText = await pdf.getText();
    // console.log(
    //   "pdf.text",
    //   pdfText.pages
    //     .map((page) => page.text.replaceAll("\n", " ").replaceAll("\t", " "))
    //     .join("")
    // );
    await pdf.destroy();
    fileContent = JSON.stringify(
      pdfText.pages
        .map((page) => page.text.replaceAll("\n", " ").replaceAll("\t", " "))
        .join("")
    );
    console.log(`Received file: ${req.file.originalname}`);
  } else if (req.body.text) {
    text = req.body.text;
    console.log("Received text:", text);
  } else {
    return res.status(400).json({ error: "No text or file provided." });
  }

  try {
    console.log("fileContent", fileContent);
    const result = await embedder(text || fileContent);

    const vector = Array.from(
      result.data
        .reduce((sum, val, i) => {
          const dim = i % result.dims[2];
          sum[dim] = (sum[dim] || 0) + val;
          return sum;
        }, [])
        .map((v) => v / result.dims[1])
    );

    console.log("Vector dimension:", vector.length);

    client.query(
      "INSERT INTO documents (content, embedding) VALUES ($1, $2)",
      [text || req.file.originalname, JSON.stringify(vector)],
      (err, dbRes) => {
        if (err) {
          console.error("Error inserting document", err.detail ?? err.message);
        } else {
          console.log("✅ Document inserted");
        }
      }
    );
    res.send(vector);
  } catch (e) {
    console.error("Embedding error:", e.message);
    res.status(500).json({ error: e.message });
  }
});

/**
 * @swagger
 * /query:
 *   post:
 *     summary: Query the database
 *     description: Query the database using the question and return the answer.
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               question:
 *                 type: string
 *                 description: The question to query the database
 *             required:
 *               - question
 *     responses:
 *       200:
 *         description: The answer to the question
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 answer:
 *                   type: string
 *                   description: The answer to the question
 *               required:
 *                 - answer
 *       500:
 *         description: Internal server error
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 error:
 *                   type: string
 *                   description: The error message
 *               required:
 *                 - error
 */
app.post("/query", async (req, res) => {
  const { question } = req.body;
  if (!question) return res.status(400).json({ error: "Missing question" });

  // Step 1: Embed the question
  const emb = await embedder(question, { pooling: "mean", normalize: true });
  const queryVector = emb.data[0];

  // Step 2: Retrieve top 3 similar documents
  const { rows } = await client.query(
    "SELECT content FROM documents ORDER BY embedding <-> $1 LIMIT 3",
    [queryVector]
  );

  const context = rows.map((r) => r.content).join("\n\n");

  // Step 3: Generate final answer using Ollama
  const prompt = `Use the following context to answer the question:\n${context}\n\nQuestion: ${question}`;
  // const answer = await ollama.run(prompt);
  const answer = await xenova
    .pipeline("text-generation", "Xenova/llama3-8b-8192")
    .then((model) => {
      return model.generate(prompt);
    })
    .catch((err) => {
      console.error("Error generating answer", err);
      return { error: err.message };
    });

  res.json({ answer });
});

app.listen(3000, () => {
  console.log("Server is running on port 3000");
});
