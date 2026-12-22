import {V86} from './package/build/libv86.mjs';
let line='';
const emu=new V86({wasm_path:'package/build/v86.wasm',bios:{url:'seabios.bin'},vga_bios:{url:'vgabios.bin'},bzimage:{url:'kernel'},initrd:{url:'initrd'},cmdline:'console=ttyS0,115200 earlyprintk=serial rdinit=/init nokaslr noapic acpi=off',memory_size:256*1024*1024,autostart:true});
emu.add_listener('serial0-output-byte',b=>{
 let c=String.fromCharCode(b);process.stdout.write(c);line=(line+c).slice(-128);
 if(line.includes('BENCH_FAILED'))process.exit(1);
 if(line.includes('BENCH_DONE'))process.exit(0);
});
setTimeout(()=>process.exit(2),150000);
