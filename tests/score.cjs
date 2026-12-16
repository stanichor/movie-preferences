// Exercise the exact calculator code with deterministic artificial users.
const fs = require('fs');
const assert = require('assert').strict;
const path = require('path');
const assets = path.resolve(process.argv[2]);
const core = require(path.join(assets, 'js/movie-preference-upload-core.js'));
const meta = JSON.parse(fs.readFileSync(path.join(assets,'jsons/movie-preference-upload.json')));
const buf = fs.readFileSync(path.join(assets,'data/movie-preference-embeddings.f32'));
const vectors = new Float32Array(buf.buffer, buf.byteOffset, buf.length/4);
const matcher = core.makeMatcher(meta);
const parsed = core.parseDelimited('title,rating\r\n"Example, The",2\r\n','ratings.csv');
assert.deepEqual(parsed.rows,[['Example, The','2']]);
assert.deepEqual(core.parseDelimited('movieId\trating\n1\t4','ratings.tsv').rows,[['1','4']]);
assert.equal(matcher.match({title:meta.titles[0]}).selected,0);
for (const id of Object.keys(meta.ids)) {
  const key = Object.keys(meta.ids[id]).find(k => meta.ids[id][k] === 0);
  assert(key);
  assert.equal(matcher.match({title:'',[id]:key}).selected,0);
}
assert(matcher.match({title:meta.titles[1],movielens:'1'}).review);
assert(matcher.match({title:'Unknown',year:2020}).unavailable);
assert.throws(() => core.infer(meta,vectors,[0,1,2].map(index=>({index,rating:3}))),/three distinct/);
const output = [];
for (const n of [3,30,200]) {
  const rows = Array.from({length:n},(_,i)=>({index:(i*173+11)%meta.titles.length,rating:1+(i*3)%5}));
  const posterior = core.infer(meta,vectors,rows);
  const rankings = [posterior.coefficients,posterior.coefficients.map((v,i)=>v-meta.mean[i])]
    .map(b=>core.suggestMovies(meta,vectors,b,rows.map(r=>r.index)));
  output.push({rows,posterior,rankings});
}
process.stdout.write(JSON.stringify(output));
