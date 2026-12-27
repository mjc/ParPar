"use strict";

// Run after building the native addon.
var assert = require('assert');
var fs = require('fs');
var path = require('path');
var pp = require('../lib/parpar');
var dir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'parpar-staging-'));
var input = path.join(dir, 'input');
var base = path.join(dir, 'output');
var chunk = 128 * 1024;
var slice = 2 * chunk;
var data = Buffer.alloc(9 * slice + 31);
for(var i = 0; i < data.length; i++) data[i] = (i ^ (i >>> 17)) & 255;
fs.writeFileSync(input, data);

var reference;
// Four recovery slices, two input batches of four, and two output buffers.
// The native buffers also need a checksum block for every slice.
var budget;
var cases = [
	{read: slice, limit: 0, reuse: [false]},
	{read: chunk, limit: 0, reuse: [true, false]}
];

function run() {
	if(!cases.length) {
		assert(budget > 0, "missing CPU staging budget");
		fs.unlinkSync(input);
		fs.rmdirSync(dir);
		console.log('Staging tests passed');
		return;
	}
	var test = cases.shift();
	pp.fileInfo([input], function(err, files) {
		assert.ifError(err);
		var gen = new pp.PAR2Gen(files, slice, {
			outputBase: base, outputVolumeCount: 0, recoverySlices: 4,
			gfMethod: 0, numThreads: 2, processBatchSize: 4,
			recDataSize: 2, hashBatchSize: 2, seqReadSize: test.read,
			memoryLimit: test.limit
		});
		var reuse = [];
		gen.run(function(event) {
			if(event == 'begin_chunk_pass' && test.read == chunk && !budget) {
				// Include padding and a checksum block for each CPU domain.
				var info = gen.gf_info();
				budget = 12 * info.slice_mem + 2 * chunk;
				cases.push({read: chunk, limit: budget - 1, reuse: [false, false]});
				cases.push({read: chunk, limit: budget, reuse: [true, false]});
			}
			if(event == 'chunk_pass_complete')
				reuse.push((gen._chunker || gen.par2).retainInput);
		}, function(err) {
			assert.ifError(err);
			assert.deepStrictEqual(reuse, test.reuse);
			var output = fs.readFileSync(base + '.par2');
			fs.unlinkSync(base + '.par2');
			if(reference) assert(output.equals(reference));
			else reference = output;
			run();
		});
	});
}
run();
