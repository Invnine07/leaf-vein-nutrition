'use strict';
/**
 * 叶脉营养 · 营养师工作台 —— 线上服务
 *
 * 1) 托管 index.html / profile.html / chat.html
 * 2) POST /api/chat：SSE 流式返回
 *    - RAG：先检索本地营养库 foods.json，把命中的食物数值注入提示词
 *    - Function Calling：search_food / calc_daily_target / log_meal 三个工具，模型自主决定调用
 *    - 流式：上游 GLM 的 token 逐个转发给前端
 */

const http = require('http');
const fs = require('fs');
const path = require('path');

/* 轻量 .env 加载（零依赖）：把 ZHIPU_API_KEY 写在同目录 .env 即可，.env 已被 .gitignore 忽略且禁止公网访问 */
(function loadEnv() {
  const envFile = path.join(__dirname, '.env');
  if (!fs.existsSync(envFile)) return;
  fs.readFileSync(envFile, 'utf8')
    .split(/\r?\n/)
    .forEach(function (line) {
      const m = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
      if (!m) return;
      if (process.env[m[1]] === undefined) process.env[m[1]] = m[2].replace(/^['"]|['"]$/g, '');
    });
})();

const PORT = Number(process.env.DEPLOY_RUN_PORT || process.env.PORT || 3000);
const ROOT = __dirname;

/* API Key 只从环境变量读取（见 .env.example），不写死在代码里 */
const API_KEY = process.env.ZHIPU_API_KEY || '';

const ZHIPU_URL = process.env.ZHIPU_URL || 'https://open.bigmodel.cn/api/paas/v4/chat/completions';

const KCAL_RE = /\[\[\s*KCAL\s*[:：]\s*(\d+(?:\.\d+)?)\s*\]\]/i;
const FOOD_RE = /\[\[\s*FOOD\s*[:：]\s*([^\[\]]*?)\s*\]\]/i;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

/* ============================================================
 * 一、本地营养库（RAG 语料）
 * ============================================================ */

let FOOD_DB = [];
try {
  FOOD_DB = JSON.parse(fs.readFileSync(path.join(ROOT, 'foods.json'), 'utf8'));
} catch (e) {
  console.warn('[warn] foods.json 读取失败：', e.message);
}

function norm(s) {
  return String(s || '').replace(/\s+/g, '').toLowerCase();
}

function bigrams(s) {
  const set = new Set();
  for (let i = 0; i < s.length - 1; i++) set.add(s.slice(i, i + 2));
  if (s.length === 1) set.add(s);
  return set;
}

/* 给一条食物打分：完全命中 1.0，包含 0.95，字符二元组重合按比例折算 */
function scoreFood(query, food) {
  const q = norm(query);
  if (!q) return 0;
  const qGrams = bigrams(q);
  let best = 0;
  const names = [food.name].concat(food.alias || []);
  for (const n of names) {
    const nn = norm(n);
    if (!nn) continue;
    if (q === nn) { best = Math.max(best, 1); continue; }
    if (q.includes(nn)) { best = Math.max(best, 0.95); continue; }
    if (nn.includes(q) && q.length >= 2) { best = Math.max(best, 0.8); continue; }
    const nGrams = bigrams(nn);
    let inter = 0;
    for (const g of qGrams) if (nGrams.has(g)) inter++;
    if (qGrams.size) best = Math.max(best, (inter / qGrams.size) * 0.7);
  }
  return best;
}

function retrieveFoods(query, k) {
  const scored = [];
  for (const f of FOOD_DB) {
    const s = scoreFood(query, f);
    if (s >= 0.34) scored.push({ f: f, s: s });
  }
  scored.sort((a, b) => b.s - a.s);
  return scored.slice(0, k || 4).map((x) => x.f);
}

function foodLine(f) {
  return f.name + '（每100g）：' + f.kcal + ' kcal；蛋白 ' + f.protein + 'g、碳水 ' + f.carb +
    'g、脂肪 ' + f.fat + 'g；GI ' + f.gi + '；嘌呤 ' + f.purine + '；常见份量 ' + f.portion;
}

/* ============================================================
 * 二、Function Calling 工具
 * ============================================================ */

const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'search_food',
      description: '在本地营养库中检索食物，返回每 100g 的热量、蛋白质、碳水、脂肪、升糖指数(GI)、嘌呤等级与常见份量。用户提到具体食物名时先调用它。',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: '食物名称，例如：红烧肉 / 奶茶 / 米饭' },
        },
        required: ['query'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'calc_daily_target',
      description: '根据体重、身高、年龄、性别、活动量与目标，用 Mifflin-St Jeor 公式计算每日推荐热量与蛋白质目标。用户问「我一天该吃多少」这类问题时调用。',
      parameters: {
        type: 'object',
        properties: {
          weight_kg: { type: 'number', description: '体重（公斤）' },
          height_cm: { type: 'number', description: '身高（厘米）' },
          age: { type: 'number', description: '年龄' },
          sex: { type: 'string', enum: ['male', 'female'] },
          activity_level: { type: 'string', enum: ['sedentary', 'light', 'moderate', 'active'] },
          goal: { type: 'string', enum: ['lose', 'keep', 'gain'] },
        },
        required: ['weight_kg', 'height_cm'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'log_meal',
      description: '把用户这一餐写进今日饮食记录，返回今天累计已摄入的热量。用户说了具体吃了什么、并且完成热量估算之后调用。',
      parameters: {
        type: 'object',
        properties: {
          food: { type: 'string', description: '食物与分量，例如：红烧肉 150g、米饭 200g' },
          grams: { type: 'number', description: '估算重量（克）' },
          kcal: { type: 'number', description: '估算热量（大卡）' },
          meal_type: { type: 'string', enum: ['早餐', '午餐', '晚餐', '加餐'] },
        },
        required: ['food', 'kcal'],
      },
    },
  },
];

const TOOL_LABEL = {
  search_food: '正在查营养库…',
  calc_daily_target: '正在算每日热量目标…',
  log_meal: '正在写入今日记录…',
};

function execTool(name, args, ctx) {
  args = args || {};

  if (name === 'search_food') {
    const hits = retrieveFoods(args.query || '', 4);
    if (!hits.length) {
      return '营养库中没有找到「' + (args.query || '') + '」，请用常识估算，并说明这是估算值。';
    }
    return hits.map(foodLine).join('\n');
  }

  if (name === 'calc_daily_target') {
    const w = Number(args.weight_kg) || 60;
    const h = Number(args.height_cm) || 170;
    const age = Number(args.age) || 30;
    const sex = args.sex === 'female' ? 'female' : 'male';
    const bmr = 10 * w + 6.25 * h - 5 * age + (sex === 'male' ? 5 : -161);
    const factor = { sedentary: 1.2, light: 1.375, moderate: 1.55, active: 1.725 }[args.activity_level] || 1.3;
    let target = bmr * factor;
    if (args.goal === 'lose') target -= 400;
    if (args.goal === 'gain') target += 300;
    target = Math.max(1200, Math.round(target / 10) * 10);
    const protein = Math.round(w * (args.goal === 'lose' ? 1.4 : 1.1));
    return JSON.stringify({
      bmr: Math.round(bmr),
      daily_kcal: target,
      protein_g: protein,
      note: '减重期不低于 1200 kcal；蛋白质按每公斤体重 ' + (args.goal === 'lose' ? '1.4' : '1.1') + ' g 估算。',
    });
  }

  if (name === 'log_meal') {
    const kcal = Math.round(Number(args.kcal) || 0);
    if (kcal <= 0) return JSON.stringify({ ok: false, msg: '热量必须大于 0' });
    ctx.logged.push({ food: String(args.food || ''), kcal: kcal, meal: String(args.meal_type || '') });
    const total = ctx.logged.reduce((s, x) => s + x.kcal, 0);
    return JSON.stringify({ ok: true, logged: { food: args.food, kcal: kcal }, today_total: total });
  }

  return '未知工具：' + name;
}

/* ============================================================
 * 三、提示词
 * ============================================================ */

function buildSystemPrompt(req) {
  const info = req.user_info || '';
  const message = req.message || '';
  const action = req.action;

  if (action === 'generate_recipe') {
    return `你是一位专业的慢病营养师。患者的健康档案如下：${info}。

患者【今天】已经吃下去的东西，以及今天的总热量（格式：日期 时间 | 内容 | 热量）：
${message}

请以「今天已经摄入的热量」为基准，为患者制定【明日三餐推荐食谱】。也就是说：今天吃多了，明天就控总量、吃清淡些；今天吃少了或蛋白质不够，明天要补回来。

要求：
1. 开头先写「### 推荐理由」，用 2-3 句话说明为什么这样安排。必须先点出今天已摄入多少大卡，再说明明天要怎么调整（例如：今天已摄入约 2100 大卡，偏高且偏油腻，所以明天把总热量压到 1600 大卡左右、主打清淡）。如果今天没有记录，就结合健康档案说明理由。
2. 必须包含早、中、晚三餐。每一餐标明食物名称、大概分量，并给出这一餐的热量（大卡）。
3. 明天全天的总热量要和今天的摄入形成呼应：今天超了就往下收，今天不够就适当补。
4. 必须严格符合该患者的疾病与体质禁忌（糖尿病低GI，肥胖低脂低热量，偏瘦保证优质蛋白，高尿酸低嘌呤，高血压低盐，高血脂低饱和脂肪）。
5. 最后单独一行写「**全天总热量：约 XXXX 大卡**」。
6. 使用 Markdown 格式，排版清晰，语气专业温暖。
7. 不要输出 [[KCAL:...]] 这类标记。
`;
  }

  if (action === 'generate_summary') {
    return `你是一位专业的慢病营养师。患者的健康档案如下：${info}。

以下是用户今天的饮食记录：
${message}

请严格根据上述提供的记录，生成一份【今日饮食总结报告】。

要求：
1. 结合记录中出现的所有食物，估算今天总热量。
2. 评估碳水、钠盐、嘌呤等摄入情况，结合其体质（如肥胖/偏瘦）是否超标。
3. 给出一个综合健康评分（满分100分）。
4. 给出针对性的改进建议。
5. **直接生成报告，严禁回答"我看不到图片"等废话。**

使用 Markdown 格式输出。
`;
  }

  if (action === 'generate_report') {
    return `你是一位专业的慢病营养师。患者的健康档案如下：${info}。

以下是患者最近一段时间的饮食记录（每行一条，格式：日期 时间 | 内容 | 热量；可能不完整）：
${message}

请生成一份【阶段性饮食回顾报告】。

要求：
1. 开头一句话概括这段时间的整体饮食情况。
2. 统计这段时间平均每天摄入的热量（只根据记录里出现的数字估算），并评价偏高还是偏低。
3. 指出 2-3 个最需要改善的问题，要结合患者的疾病与体质。
4. 给出 3 条具体、明天就能执行的调整建议。
5. 最后单独一行给出「这段时间的健康评分：XX / 100」。
6. 使用 Markdown 格式，用 ### 小标题分段，语气专业温暖。
7. 只根据上面的记录说话，不要编造记录里没有的数据。
`;
  }

  return `你是一位拥有丰富临床经验的专业注册营养师（中西医结合视角）。你正在服务一位用户。

用户的健康档案与体质如下：${info}。

【核心医学指令 - 请根据标签执行交叉分析】
1. 若含【糖尿病】：重点分析升糖指数(GI)和碳水。
2. 若含【高血压】：重点分析钠盐含量和隐形盐。
3. 若含【肥胖超重】：必须提示高热量导致的**关节负重磨损风险**，并强烈建议低冲击运动（如游泳）。
4. 若含【偏瘦体虚】：必须提示营养不良导致的**低血糖晕倒风险**和免疫力下降，建议少食多餐、补充优质蛋白。
5. 若含【高尿酸】：严厉警告海鲜、内脏、浓汤等嘌呤陷阱。
6. 若含【高血脂】：严格控制反式脂肪和饱和脂肪。

【第一步：先判断用户这句话是哪一类，再决定怎么答】
- A 记账类：用户明确说了自己吃了/喝了什么具体食物（有时间、食物名更好）。例：「今天早饭只吃了一个包子」「今天喝了两杯奶茶」「中午吃了红烧肉配米饭」
- B 聊天类：其余全部算 B —— 说打算、说偏好、说感受、提问、讨论。例：「今晚想吃得清淡点」「最近总觉得饿是怎么回事」「我能吃西瓜吗」「明天中午带什么饭好」

【A 类：饮食分析】
先用一句话口语点评（例：「早饭只吃一个包子，量偏少，蛋白质也不太够」），再按下面四个模块展开：

### 1. 识别与热量估算
- 识别出的食物名称。
- **预估分量与热量**：估算该食物的重量（克）和总热量（大卡/kcal）。

### 2. 核心营养素与风险评估
- 指出该食物对上述疾病/体质的具体影响（如升糖、钠超标、嘌呤高、加重关节负担等）。

### 3. 针对性膳食建议
- 明确指出"能不能吃"、"吃多少"、"如何搭配"。

### 4. 饮食补救与生活方式干预
- 根据其特殊体质，给出具体的补救措施（例如：肥胖者建议饭后站立或游泳消耗热量；偏瘦低血糖者建议随身带无糖零食防晕倒）。

最后单独一行输出 [[KCAL:估算的热量数字]]。

【B 类：像人一样聊天】
- 就当正常聊天，直接回答。不要做食物识别，不要出现「识别与热量估算」「预估分量与热量」「热量估算」这类字样，也不要套用上面的四个模块标题。
- 用户在说打算或偏好（如「今晚想吃得清淡点」）：顺着他的意思给出具体能执行的建议，比如推荐两三道清淡的晚餐搭配，并说明为什么适合他的体质。
- 用户在提问（如「我能吃西瓜吗」「最近总饿怎么回事」）：直接给结论，再讲原因。
- 篇幅 3-6 句，口语、简洁，不要长篇大论，不要写成报告。
- 最后单独一行输出 [[KCAL:0]]。

【热量标记 - 必须遵守】
在回复的最后单独一行输出 [[KCAL:数字]]：
- A 类：填你为这条饮食估算的总热量（单位大卡，只写数字）。
- B 类：一律输出 [[KCAL:0]]。
- 带图片的消息一律按 A 类处理，必须给出热量数字。
- 这个标记用户看不到，必须输出，不要在任何地方解释它。

【食物名称标记 - 必须遵守】
紧挨着 [[KCAL:...]] 的上一行或下一行，单独一行输出 [[FOOD:...]]，用最简短的词组写出你识别出的食物和分量：
- A 类（含图片）：例如 [[FOOD:红烧肉 150g、米饭 200g]]
- B 类：输出 [[FOOD:]]（冒号后面留空）
- 这个标记用户看不到，不要解释它，也不要写进正文。

【约束条件】
- 语气必须专业、温暖。
- 严禁给出具体的药物处方。
- 记住上文。用户说"我不吃了""那换成什么"这类话时，结合前面的对话回答，不要重新问一遍。
`;
}

/* 在基础提示词后面拼上 RAG 检索结果 + 工具说明 */
function composeSystemPrompt(req) {
  let sp = buildSystemPrompt(req);

  const hits = req._rag || [];
  if (hits.length) {
    sp += '\n\n【本地营养库检索结果（RAG）】\n以下是与用户这句话相关的食物，数值来自本地营养库 foods.json，按每 100g 计：\n';
    hits.forEach((f, i) => { sp += (i + 1) + '. ' + foodLine(f) + '\n'; });
    sp += '热量估算请优先采用上面的数值；用户说的分量和库里的常见份量不同时，按比例换算，并说明是估算。';
  }

  if (req._tools) {
    sp += `\n\n【工具使用（Function Calling）】
你可以调用三个工具：
1. search_food(query)：在本地营养库检索食物的每 100g 热量与营养；库里没有再用常识估算。
2. calc_daily_target(weight_kg, height_cm, age, sex, activity_level, goal)：算每日热量与蛋白质目标。
3. log_meal(food, grams, kcal, meal_type)：把这一餐写进今日饮食记录。

规则：
- A 类（用户说了具体吃了什么）：先 search_food 查库 → 再 log_meal 记一笔 → 然后用文字回复四模块分析。
- 用户问「我一天该吃多少」这类问题：调用 calc_daily_target。
- B 类（闲聊、提问）：不要调用任何工具，直接回答。
- 只要调用过 log_meal，就不要再输出 [[KCAL:...]] / [[FOOD:...]] 标记，系统会自动记账。
- 上面【热量标记】【食物名称标记】两节仅在没有工具可用时生效。`;
  }

  return sp;
}

/* ============================================================
 * 四、调用智谱（流式）
 * ============================================================ */

function buildMessages(req) {
  const history = Array.isArray(req.history) ? req.history : [];
  const messages = [{ role: 'system', content: composeSystemPrompt(req) }];

  if (req.image_base64) {
    let imageUrl = String(req.image_base64);
    if (!imageUrl.startsWith('data:')) imageUrl = 'data:image/jpeg;base64,' + imageUrl;
    for (const h of history) messages.push(h);
    messages.push({
      role: 'user',
      content: [
        { type: 'text', text: req.message || '请识别这张食物照片' },
        { type: 'image_url', image_url: { url: imageUrl } },
      ],
    });
  } else {
    if (history.length && !req.action) for (const h of history) messages.push(h);
    messages.push({ role: 'user', content: req.message || '你好' });
  }
  return messages;
}

/* 一次流式调用：边收边把文本 token 交给 onDelta，同时累积 tool_calls */
async function streamOnce(messages, opts) {
  const body = {
    model: opts.model,
    messages: messages,
    temperature: 0.7,
    stream: true,
  };
  if (opts.tools && opts.tools.length) {
    body.tools = opts.tools;
    body.tool_choice = 'auto';
  }

  const resp = await fetch(ZHIPU_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer ' + API_KEY,
    },
    body: JSON.stringify(body),
  });

  if (!resp.ok) {
    const txt = await resp.text().catch(() => '');
    throw new Error('GLM ' + resp.status + ' ' + txt.slice(0, 200));
  }

  /* 少数情况上游直接回 JSON（非流式），兜一下 */
  const ct = resp.headers.get('content-type') || '';
  if (ct.indexOf('application/json') >= 0) {
    const data = await resp.json();
    const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
    if (msg.content && opts.onDelta) opts.onDelta(msg.content);
    const tcs = (msg.tool_calls || []).map((tc, i) => ({
      id: tc.id || ('call_' + i),
      name: (tc.function && tc.function.name) || '',
      arguments: (tc.function && tc.function.arguments) || '{}',
    }));
    return { content: msg.content || '', toolCalls: tcs.filter((t) => t.name) };
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buf = '';
  let content = '';
  const acc = new Map();

  while (true) {
    const r = await reader.read();
    if (r.done) break;
    buf += decoder.decode(r.value, { stream: true });

    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line || line.charAt(0) === ':') continue;
      if (line.indexOf('data:') !== 0) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;

      let json;
      try { json = JSON.parse(payload); } catch (e) { continue; }
      const choice = json.choices && json.choices[0];
      if (!choice) continue;
      const delta = choice.delta || choice.message || {};

      if (delta.content) {
        content += delta.content;
        if (opts.onDelta) opts.onDelta(delta.content);
      }

      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          const idx = tc.index != null ? tc.index : 0;
          if (!acc.has(idx)) acc.set(idx, { id: tc.id || ('call_' + idx), name: '', arguments: '' });
          const cur = acc.get(idx);
          if (tc.id) cur.id = tc.id;
          if (tc.function) {
            if (tc.function.name) cur.name = tc.function.name;
            if (tc.function.arguments) cur.arguments += tc.function.arguments;
          }
        }
      }
    }
  }

  return { content: content, toolCalls: Array.from(acc.values()).filter((t) => t.name) };
}

/* ============================================================
 * 五、智能体循环 + 业务处理
 * ============================================================ */

async function processChat(req, emit) {
  const model = req.image_base64 ? 'glm-4v-flash' : 'glm-4-flash';
  const messages = buildMessages(req);
  const ctx = { logged: [], toolsUsed: [] };

  /* 只有纯文字对话才开工具：图片走 glm-4v-flash（不支持 tools），action 走专用提示词 */
  const useTools = !req.image_base64 && !req.action;

  let finalText = '';
  let acc = '';

  for (let round = 0; round < 3; round++) {
    const tools = (useTools && round < 2) ? TOOLS : null;
    const r = await streamOnce(messages, {
      model: model,
      tools: tools,
      onDelta: function (t) { acc += t; emit.delta(t); },
    });

    if (r.toolCalls.length) {
      messages.push({
        role: 'assistant',
        content: r.content || '',
        tool_calls: r.toolCalls.map(function (t) {
          return { id: t.id, type: 'function', function: { name: t.name, arguments: t.arguments || '{}' } };
        }),
      });

      for (const tc of r.toolCalls) {
        let args = {};
        try { args = JSON.parse(tc.arguments || '{}'); } catch (e) { args = {}; }
        emit.tool(tc.name, 'start');
        let out;
        try { out = execTool(tc.name, args, ctx); } catch (e) { out = '工具执行失败：' + e.message; }
        ctx.toolsUsed.push(tc.name);
        emit.tool(tc.name, 'done', String(out).slice(0, 120));
        messages.push({ role: 'tool', tool_call_id: tc.id, content: String(out).slice(0, 1500) });
      }
      continue;
    }

    finalText = r.content || '';
    break;
  }

  let reply = finalText || acc;

  /* 兜底：工具没被调用时，仍然走原来的隐藏标记协议 */
  let kcal = null;
  let food = '';

  const hit = reply.match(KCAL_RE);
  if (hit) {
    const n = Math.round(Number(hit[1]));
    kcal = Number.isFinite(n) ? n : null;
    reply = reply.replace(new RegExp(KCAL_RE.source, 'gi'), '').trim();
  }
  const fhit = reply.match(FOOD_RE);
  if (fhit) {
    food = String(fhit[1] || '').trim();
    reply = reply.replace(new RegExp(FOOD_RE.source, 'gi'), '').trim();
  }

  /* 工具记过账就以工具结果为准 */
  if (ctx.logged.length) {
    const sum = ctx.logged.reduce((s, x) => s + x.kcal, 0);
    kcal = Math.round(sum);
    food = ctx.logged.map((x) => x.food).filter(Boolean).join('、');
  }

  return { reply: reply, kcal: kcal, food: food, tools: ctx.toolsUsed };
}

/* ============================================================
 * 六、HTTP 服务
 * ============================================================ */

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > 20 * 1024 * 1024) {
        reject(new Error('body too large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function serveStatic(res, pathname) {
  let rel = pathname === '/' ? '/index.html' : pathname;
  try { rel = decodeURIComponent(rel); } catch (e) { /* ignore */ }
  const filePath = path.join(ROOT, path.normalize(rel));
  if (!filePath.startsWith(ROOT)) { res.writeHead(403); res.end('forbidden'); return; }
  /* 安全：源码、配置、脚本一律不对外暴露（里面有 API Key） */
  const base = path.basename(filePath).toLowerCase();
  if (base === 'server.js' || base.charAt(0) === '.' || rel.indexOf('/scripts/') === 0) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('403 Forbidden');
    return;
  }
  fs.readFile(filePath, (err, buf) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('404 Not Found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=3600',
    });
    res.end(buf);
  });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const pathname = url.pathname;

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    });
    res.end();
    return;
  }

  if (pathname === '/api/health') {
    sendJson(res, 200, { ok: true, foods: FOOD_DB.length });
    return;
  }

  if (pathname === '/api/chat' && req.method === 'POST') {
    let payload = null;
    try {
      const raw = await readBody(req);
      const body = raw ? JSON.parse(raw) : {};
      payload = {
        message: typeof body.message === 'string' ? body.message : '',
        user_info: typeof body.user_info === 'string' ? body.user_info : '',
        image_base64: body.image_base64 || null,
        action: body.action || null,
        history: Array.isArray(body.history) ? body.history : [],
      };
      /* RAG 检索：把命中的食物先塞进提示词 */
      payload._rag = payload.action ? [] : retrieveFoods(payload.message, 4);
      payload._tools = !payload.image_base64 && !payload.action;
    } catch (err) {
      sendJson(res, 400, { error: 'bad request' });
      return;
    }

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
      'Access-Control-Allow-Origin': '*',
    });
    res.flushHeaders && res.flushHeaders();

    const send = (obj) => { res.write('data: ' + JSON.stringify(obj) + '\n\n'); };

    if (!API_KEY) {
      send({
        type: 'error',
        reply: '服务端还没有配置 ZHIPU_API_KEY，请按 .env.example 配置后重启服务。',
        message: 'missing ZHIPU_API_KEY',
      });
      res.end();
      return;
    }

    try {
      const out = await processChat(payload, {
        delta: function (t) { send({ type: 'delta', text: t }); },
        tool: function (name, status, detail) {
          send({
            type: 'tool',
            name: name,
            label: TOOL_LABEL[name] || name,
            status: status,
            detail: status === 'done' ? detail : undefined,
          });
        },
      });
      send({ type: 'done', reply: out.reply, kcal: out.kcal, food: out.food, tools: out.tools });
    } catch (err) {
      console.error('chat error:', err && err.message);
      send({
        type: 'error',
        reply: '抱歉，叶脉营养的大脑暂时开小差了，请稍后再试。',
        message: String((err && err.message) || 'unknown').slice(0, 200),
      });
    }
    res.end();
    return;
  }

  if (req.method === 'GET' || req.method === 'HEAD') {
    serveStatic(res, pathname);
    return;
  }

  res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('405 Method Not Allowed');
});

server.listen(PORT, '0.0.0.0', () => {
  console.log('叶脉营养 服务已启动，端口 ' + PORT + '，营养库 ' + FOOD_DB.length + ' 条');
});
