from PIL import Image
out=Image.new('RGB',(4*310,2*440),'#bbbbbb')
for i in range(8):
 im=Image.open('tmp/pdfs/p-'+str(i+1)+'.png');im.thumbnail((308,438));out.paste(im,(i%4*310,i//4*440))
out.save('tmp/pdfs/all.png')
