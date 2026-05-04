mkdir -p /scratch/bd2866/TransBind_GreenTF/data/tf_fastas

awk '
/^>/ {
    if (seq) {
        print seq > ("/scratch/bd2866/TransBind_GreenTF/data/tf_fastas/" id ".fasta")
    }
    split(substr($0,2), a, "_")
    id = a[3]
    print ">" id > ("/scratch/bd2866/TransBind_GreenTF/data/tf_fastas/" id ".fasta")
    seq=""
    next
}
{
    seq=$0
}
END {
    if (seq) print seq > ("/scratch/bd2866/TransBind_GreenTF/data/tf_fastas/" id ".fasta")
}
' /scratch/bd2866/GreenTF_dataset/transcription_factors.fasta